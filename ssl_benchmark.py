import numpy as np, torch, json, csv, importlib.metadata as im
from pathlib import Path
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score

class MaskedEEG(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv1d(channels+1,32,8,4,2),nn.GroupNorm(4,32),nn.GELU(),nn.Conv1d(32,64,8,4,2),nn.GroupNorm(8,64),nn.GELU())
        self.decoder=nn.Sequential(nn.ConvTranspose1d(64,32,8,4,2),nn.GELU(),nn.ConvTranspose1d(32,channels,8,4,2))
    def encode(self,x,m):
        return self.encoder(torch.cat([x*(1-m),m],1))
    def forward(self,x,m):
        return self.decoder(self.encode(x,m))
    def embed(self,x):
        z=self.encode(x,torch.zeros_like(x[:,:1]))
        return torch.cat([z.mean(-1),z.std(-1,unbiased=False)],1)

def ssl_mask(x,generator):
    n=x.shape[-1]//30
    scores=torch.rand((len(x),n),generator=generator)
    picks=scores.argsort(1)[:,:max(1,round(n*.4))]
    mask=torch.zeros(len(x),n).scatter_(1,picks,1.)
    return mask.repeat_interleave(30,dim=1).unsqueeze(1).to(x.device)

def ssl_loss(model,x,generator):
    m=ssl_mask(x,generator)
    return ((model(x,m)-x).square()*m).sum()/(m.sum()*x.shape[1])

def ssl_evaluate(x,y,g,folds=5,epochs=12,batch=64,seed=2026,device='cuda',out='ssl_results'):
    assert x.ndim==3 and x.shape[1:]==(64,480) and len(x)==len(y)==len(g)
    results=[]; audit=[]
    for f,(tr,te) in enumerate(GroupKFold(folds).split(x,y,g),1):
        a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+f).split(x[tr],y[tr],g[tr]))
        fit,val=tr[a],tr[b]
        fg,vg,tg=map(lambda ix:set(g[ix].tolist()),(fit,val,te))
        assert not(fg&vg or fg&tg or vg&tg)
        mu=x[fit].mean(axis=(0,2),keepdims=True); sd=x[fit].std(axis=(0,2),keepdims=True).clip(1e-5)
        def norm(ix): return torch.from_numpy(((x[ix]-mu)/sd).astype(np.float32))
        xf,xv,xt=norm(fit),norm(val),norm(te)
        torch.manual_seed(seed+f); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
        net=MaskedEEG().to(device); random_net=MaskedEEG().to(device); random_net.load_state_dict(net.state_dict())
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.001)
        loader=DataLoader(xf,batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(seed+f))
        gen=torch.Generator().manual_seed(seed+f+100)
        best=float('inf'); best_state=None; hist=[]
        for e in range(epochs):
            net.train(); ls=[]
            for xb in loader:
                opt.zero_grad(); loss=ssl_loss(net,xb.to(device),gen); loss.backward(); opt.step(); ls.append(float(loss.detach().cpu()))
            net.eval(); vl=[]; vg_gen=torch.Generator().manual_seed(seed+f+200)
            with torch.no_grad():
                for xb in DataLoader(xv,batch_size=batch):
                    vl.append((len(xb),float(ssl_loss(net,xb.to(device),vg_gen).cpu())))
            v=sum(n*l for n,l in vl)/sum(n for n,l in vl)
            hist.append({'epoch':e+1,'train_masked_mse':float(np.mean(ls)),'validation_masked_mse':v})
            if v<best: best=v; best_state={k:t.detach().cpu().clone() for k,t in net.state_dict().items()}; best_epoch=e+1
        net.load_state_dict(best_state)
        def embed(model,data):
            model.eval()
            with torch.no_grad(): return np.concatenate([model.embed(b.to(device)).cpu().numpy() for b in DataLoader(data,batch_size=batch)])
        z={'SSL':(embed(net,xf),embed(net,xt)), 'Random':(embed(random_net,xf),embed(random_net,xt))}
        rng=np.random.default_rng(seed+f)
        order={int(k):rng.permutation(np.flatnonzero(y[fit]==k)) for k in np.unique(y[fit])}
        for frac in (.1,.25,1.):
            ix=np.concatenate([o[:max(1,int(round(len(o)*frac)))] for o in order.values()])
            for name,(ztr,zte) in z.items():
                probe=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=seed))
                probe.fit(ztr[ix],y[fit][ix]); prob=probe.predict_proba(zte)[:,1]; pred=(prob>=.5).astype(int)
                results.append({'fold':f,'model':name,'label_fraction':frac,'labels':len(ix),'n_test':len(te),'balanced_accuracy':float(balanced_accuracy_score(y[te],pred)),'macro_f1':float(f1_score(y[te],pred,average='macro',zero_division=0)),'roc_auc':float(roc_auc_score(y[te],prob))})
        audit.append({'fold':f,'pretrain_subject_ids':sorted(fg),'validation_subject_ids':sorted(vg),'test_subject_ids':sorted(tg),'pretrain_trials':len(fit),'validation_trials':len(val),'test_trials':len(te),'best_epoch':best_epoch,'best_validation_masked_mse':best,'history':hist})
        print('SSL fold',f,'complete; best validation MSE',round(best,4),'25% labels BA',[(r['model'],round(r['balanced_accuracy'],4)) for r in results if r['fold']==f and r['label_fraction']==.25],flush=True)
    summary={}
    for name in ('SSL','Random'):
        for frac in (.1,.25,1.):
            rr=[r for r in results if r['model']==name and r['label_fraction']==frac]
            summary[f'{name}_{frac}']={m:{'mean':float(np.mean([r[m] for r in rr])),'sd':float(np.std([r[m] for r in rr],ddof=1))} for m in ('balanced_accuracy','macro_f1','roc_auc')}
    p=Path(out); p.mkdir(parents=True,exist_ok=True)
    report={'dataset':'PhysioNet EEGMMIDB v1.0.0','n_subjects':len(set(g)),'subject_ids':sorted(set(g.tolist())),'n_trials':len(y),'class_counts':{str(int(k)):int(v) for k,v in zip(*np.unique(y,return_counts=True))},'config':{'folds':folds,'epochs':epochs,'batch':batch,'seed':seed,'device':device,'mask_fraction':.4,'patch_samples':30,'label_fractions':[.1,.25,1.]},'encoder_params':sum(t.numel() for t in net.encoder.parameters()),'autoencoder_params':sum(t.numel() for t in net.parameters()),'versions':{k:im.version(k) for k in ('numpy','scipy','scikit-learn','torch')},'audit':audit,'fold_results':results,'summary':summary}
    (p/'ssl_evaluation.json').write_text(json.dumps(report,indent=2))
    with (p/'ssl_fold_metrics.csv').open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    print(json.dumps(summary,indent=2),flush=True)
    return report

if __name__=='__main__':
    import argparse
    from eeg_data import load_eeg
    p=argparse.ArgumentParser(); p.add_argument('--data-root',default='data');p.add_argument('--out',default='results/full');p.add_argument('--subjects',type=int,default=109);p.add_argument('--epochs',type=int,default=12);p.add_argument('--folds',type=int,default=5);args=p.parse_args()
    x,y,g,skipped=load_eeg(range(1,args.subjects+1),args.data_root)
    print('Actual samples',x.shape,'Skipped',skipped)
    ssl_evaluate(x,y,g,folds=args.folds,epochs=args.epochs,device='cuda' if torch.cuda.is_available() else 'cpu',out=args.out)
