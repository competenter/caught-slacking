"""Prediction step of the encoder-free candidate for bt.box: everything else (reading test/, pixel features, checks, interval rule, writing predictions.csv, exit codes) is bt.box, unchanged.
Per second: the offset trees and the mixed-effects network are each given the value distribution of their plain reference model on the same videos (ranks unchanged, no labels), then averaged."""
import numpy as np
def mapped(score,ref):
    out=np.empty(len(score),np.float32); out[np.argsort(score,kind='stable')]=np.sort(ref); return out
def predict_probs(bundle,bdir,blocks_per_video,embs):
    import lightgbm as lgb, torch
    from bt.seq import TemporalNet
    n=[len(e) for e in embs]
    if not any(n): return [np.zeros(0) for _ in n]
    F=[np.concatenate([b[k] for k in bundle['blocks']],1).astype(np.float32) if m else None for b,m in zip(blocks_per_video,n)]; X=np.concatenate([f for f in F if f is not None]); c=bundle['components'][0]
    me,ref=(lgb.Booster(model_file=str(bdir/f)).predict(X,num_threads=8,raw_score=i==0) for i,f in enumerate(c['trees'])); out=[mapped(me,ref)]
    torch.set_num_threads(8); mu,sd=np.array(bundle['mu'],np.float32),np.array(bundle['sd'],np.float32); N=[]
    for f in c['nets']:
        w=torch.load(bdir/f,map_location='cpu',weights_only=True); net=TemporalNet(w['inp.0.weight'].shape[1]); net.load_state_dict(w); net.eval(); p=[]
        with torch.inference_mode():
            for x,e in zip(F,embs):
                if x is None: continue
                z=np.concatenate([(e.astype(np.float16)*np.float16(10)).astype(np.float32),np.clip((x-mu)/sd,-12,12).astype(np.float16).astype(np.float32)],1); p.append(torch.sigmoid(net(torch.from_numpy(z)[None],torch.ones(1,len(z)))).numpy()[0])
        N.append(np.concatenate(p))
    out.append(mapped(*N)); P=(out[0]+out[1])/2; r,i=[],0
    for m in n: r.append(P[i:i+m]); i+=m
    return r
