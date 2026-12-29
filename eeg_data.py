"""Cross-subject left/right motor imagery benchmark (EEGMMIDB v1.0.0)."""
from __future__ import annotations
import argparse, csv, json, random
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SAMPLE_RATE = 160
RUNS = (4, 8, 12)
START, STOP = .5, 3.5

def load_eeg(subjects, data_root):
    import mne
    from mne.datasets import eegbci
    mne.set_log_level("WARNING")
    data_root = Path(data_root)
    data_root.mkdir(parents=True, exist_ok=True)
    xs, ys, groups, skipped = [], [], [], []
    ref_channels = None
    sos = butter(4, [4, 40], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    for sub in subjects:
        sx, sy = [], []
        try:
            paths = eegbci.load_data(sub, list(RUNS), path=str(data_root), update_path=False)
            for path in paths:
                raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
                eegbci.standardize(raw)
                if raw.info["sfreq"] != SAMPLE_RATE or len(raw.ch_names) != 64:
                    raise ValueError("unexpected channel count or sample rate")
                channels = tuple(raw.ch_names)
                if ref_channels is None:
                    ref_channels = channels
                if set(channels) != set(ref_channels):
                    raise ValueError("inconsistent electrode set")
                raw.reorder_channels(list(ref_channels))
                sig = raw.get_data() * 1e6
                sig = sosfiltfilt(sos, sig, axis=-1)
                events, event_id = mne.events_from_annotations(raw, event_id={"T1": 1, "T2": 2}, verbose="ERROR")
                for event in events:
                    onset = int(event[0] - raw.first_samp)
                    start = onset + int(START * SAMPLE_RATE)
                    stop = onset + int(STOP * SAMPLE_RATE)
                    if start < 0 or stop > sig.shape[-1]:
                        continue
                    trial = sig[:, start:stop]
                    if np.isfinite(trial).all():
                        sx.append(trial.astype(np.float32))
                        sy.append(int(event[2] - 1))
            if not sx or len(set(sy)) != 2:
                raise ValueError("no usable examples for both classes")
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            skipped.append({"subject": int(sub), "reason": str(exc)})
            print(f"Subject {sub:03d} excluded: {exc}")
            continue
        xs.extend(sx)
        ys.extend(sy)
        groups.extend([sub] * len(sy))
        print(f"Subject {sub:03d}: {len(sy)} epochs")
    if not xs:
        raise RuntimeError("No actual EEG data loaded. Check data access and acquisition.")
    return np.stack(xs), np.asarray(ys, dtype=np.int64), np.asarray(groups), skipped

def band_features(x):
    freqs, psd = welch(x, fs=SAMPLE_RATE, nperseg=SAMPLE_RATE, axis=-1)
    f = [np.log(np.maximum(psd[..., (freqs >= lo) & (freqs < hi)].mean(-1), 1e-10))
         for lo, hi in [(4,8), (8,12), (12,16), (16,24), (24,30), (30,40)]]
    return np.concatenate(f, axis=1)

class CompactEEGCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, (1, 33), padding=(0,16), bias=False),
            nn.BatchNorm2d(16), nn.ELU(),
            nn.Conv2d(16, 32, (channels,1), groups=16, bias=False),
            nn.BatchNorm2d(32), nn.ELU(), nn.AvgPool2d((1,4)), nn.Dropout(.25),
            nn.Conv2d(32, 32, (1,17), padding=(0,8), groups=32, bias=False),
            nn.Conv2d(32, 32, 1, bias=False),
            nn.BatchNorm2d(32), nn.ELU(), nn.AdaptiveAvgPool2d((1,8)), nn.Flatten(),
            nn.Dropout(.25), nn.Linear(256, 2))
    def forward(self, x):
        return self.net(x.unsqueeze(1))

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def metric(y, p):
    pred = (p >= .5).astype(int)
    return {"balanced_accuracy": float(balanced_accuracy_score(y,pred)),
            "macro_f1": float(f1_score(y,pred,average="macro",zero_division=0)),
            "roc_auc": float(roc_auc_score(y,p))}

def group_splits(y,g,folds):
    for tr,te in GroupKFold(folds).split(np.zeros(len(y)),y,g):
        assert not set(g[tr]) & set(g[te])
        if len(np.unique(y[te])) != 2 or len(np.unique(y[tr])) != 2:
            raise ValueError("A fold lacks one class")
        yield tr,te

def cnn_fit(x,y,g,tr,te,epochs,batch,seed,device):
    seed_all(seed)
    fit_rel,val_rel = next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(x[tr], y[tr], g[tr]))
    fit,val = tr[fit_rel],tr[val_rel]
    assert not (set(g[fit]) & set(g[val]) or set(g[fit]) & set(g[te]) or set(g[val]) & set(g[te]))
    mean = x[fit].mean(axis=(0,2),keepdims=True)
    sd = x[fit].std(axis=(0,2),keepdims=True).clip(1e-5)
    def prepare(indices):
        return torch.from_numpy(((x[indices]-mean)/sd).astype(np.float32))
    ds = TensorDataset(prepare(fit), torch.from_numpy(y[fit]))
    loader = DataLoader(ds,batch_size=batch,shuffle=True,generator=torch.Generator().manual_seed(seed))
    model = CompactEEGCNN(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.001)
    criterion = nn.CrossEntropyLoss()
    def probabilities(a):
        model.eval()
        result=[]
        with torch.no_grad():
            for b in DataLoader(a,batch_size=batch):
                result.append(model(b.to(device)).softmax(-1)[:,1].cpu().numpy())
        return np.concatenate(result)
    best_score=-1; best=None; best_epoch=0; stale=0
    vx=prepare(val)
    for epoch in range(epochs):
        model.train()
        for xb,yb in loader:
            optimizer.zero_grad()
            loss=criterion(model(xb.to(device)),yb.to(device))
            loss.backward(); optimizer.step()
        score=metric(y[val],probabilities(vx))["balanced_accuracy"]
        if score>best_score:
            best_score=score; best_epoch=epoch+1
            best={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            stale=0
        else:
            stale+=1
            if stale>=5: break
    model.load_state_dict(best)
    return probabilities(prepare(te)), sum(p.numel() for p in model.parameters()), best_epoch, sorted(set(g[val].tolist()))

def run(x,y,g,folds=5,epochs=20,batch=64,seed=2026,device="cpu"):
    feats=band_features(x)
    records=[]
    for index,(tr,te) in enumerate(group_splits(y,g,folds),1):
        pipeline=make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,random_state=seed))
        pipeline.fit(feats[tr],y[tr])
        info={"fold":index,"subjects_train":len(set(g[tr])),"subjects_test":len(set(g[te])),
              "test_subject_ids":sorted(set(g[te].tolist())),"n_test":len(te)}
        records.append(dict(info,model="LogisticRegression_bandpower",**metric(y[te],pipeline.predict_proba(feats[te])[:,1])))
        p,params,best_epoch,val_ids=cnn_fit(x,y,g,tr,te,epochs,batch,seed+index,device)
        records.append(dict(info,model="CompactEEGCNN",**metric(y[te],p),params=params,best_epoch=best_epoch,validation_subject_ids=val_ids))
        print(f"Fold {index}: {records[-2]['model']} BA={records[-2]['balanced_accuracy']:.3f}, CNN BA={records[-1]['balanced_accuracy']:.3f}")
    return records

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data-root",default="data")
    p.add_argument("--out",default="results")
    p.add_argument("--subjects",type=int,default=109,help="First N dataset subject IDs; use all 109 for final benchmark")
    p.add_argument("--folds",type=int,default=5)
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
    args=p.parse_args()
    device=("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA is unavailable")
    if args.subjects<args.folds+1 or not 1<=args.subjects<=109 or args.epochs<1:
        raise ValueError("Invalid subject, fold, or epoch count")
    seed_all(args.seed)
    x,y,g,skipped=load_eeg(range(1,args.subjects+1),args.data_root)
    if len(set(g))<args.folds+1: raise RuntimeError("Too few loaded subjects")
    records=run(x,y,g,args.folds,args.epochs,args.batch,args.seed,device)
    summary={}
    for model in sorted(set(r["model"] for r in records)):
        summary[model]={m:{"mean":float(np.mean([r[m] for r in records if r["model"]==model])),
                           "sd":float(np.std([r[m] for r in records if r["model"]==model],ddof=1))}
                        for m in ("balanced_accuracy","macro_f1","roc_auc")}
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    result={"dataset":"PhysioNet EEGMMIDB v1.0.0","label":"T1=left imagery, T2=right imagery, runs 4,8,12",
            "n_subjects":len(set(g)),"n_epochs":len(y),"shape":list(x.shape),"skipped":skipped,
            "config":vars(args),"device":device,"fold_results":records,"summary":summary}
    (out/"evaluation.json").write_text(json.dumps(result,indent=2))
    keys=sorted(set().union(*(r.keys() for r in records)))
    with (out/"fold_metrics.csv").open("w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=keys);w.writeheader();w.writerows(records)
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    main()

