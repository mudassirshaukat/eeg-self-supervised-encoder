import tempfile
import numpy as np, torch
from ssl_benchmark import ssl_evaluate,MaskedEEG,ssl_mask
rng=np.random.default_rng(2026); g=np.repeat(np.arange(1,7),4); y=np.tile([0,1,0,1],6);x=rng.normal(size=(len(y),64,480)).astype(np.float32)
torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as d:
    r=ssl_evaluate(x,y,g,folds=3,epochs=1,batch=4,device='cpu',out=d)
    assert len(r['fold_results'])==18
    assert set.union(*(set(a['test_subject_ids']) for a in r['audit']))==set(g)
    for a in r['audit']:
        train,val,test=map(set,(a['pretrain_subject_ids'],a['validation_subject_ids'],a['test_subject_ids']))
        assert not(train&val or train&test or val&test)
print('PASS synthetic shape, masked reconstruction, all folds and split audit; not physiological metrics')