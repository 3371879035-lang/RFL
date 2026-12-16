from base364 import *
from material364 import rd
from rfl_conditional_bundle_credit_v364 import SwitchNet
from torch.nn import functional as F
from copy import deepcopy
def one(i):
    try:
        setup_cpu();torch.manual_seed(C['train_seed']+i);rng=np.random.default_rng(C['train_seed']+i);other=[j for j in C['sources'] if j!=i]
        rows=[rd(D/f'{j}_rows.npz') for j in other];physical=0
        for r in rows:
            _,inv=np.unique(r['r'],return_inverse=True);assert np.allclose(np.bincount(inv,weights=r['weight']),1.);physical+=len(np.unique(r['r']))
        X=torch.from_numpy(np.concatenate([r['X'] for r in rows]));y=torch.from_numpy(np.concatenate([r['target'] for r in rows]).astype('i8')+1)
        wt=np.concatenate([r['weight'] for r in rows]);assert abs(wt.sum()-physical)<1e-6;wt=tensor(wt*len(wt)/wt.sum());del rows
        init=SwitchNet(C['hidden']);nets={k:deepcopy(init) for k in C['learn']}
        opts={k:torch.optim.AdamW(n.parameters(),lr=C['lr'],weight_decay=C['wd']) for k,n in nets.items()}
        ne=0;epochs=[]
        for ep in range(C['epochs']):
            order=rng.permutation(len(y));ss=Counter()
            for off in range(0,len(order),C['batch']):
                ix=order[off:off+C['batch']];a,t,w=X[ix],y[ix],wt[ix]
                for k,net in nets.items():
                    loss=(F.cross_entropy(net(a,k),t,reduction='none')*w).mean()
                    opts[k].zero_grad();loss.backward();opts[k].step();ss[k]+=float(loss.detach())*len(ix)
                ne+=1
            epochs.append({k:v/len(order) for k,v in ss.items()})
        for k,net in nets.items():torch.save(net.state_dict(),FIT/f'{i}_{k}.pt')
        save(FIT/f'{i}.json',dict(i=i,train_sources=other,rows=len(y),distinct_physical_receivers=physical,class_counts=np.bincount(y.numpy(),minlength=3).tolist(),
            parameters=sum(p.numel() for p in init.parameters()),updates_per_net=ne,epochs=epochs))
        print('fit',i,len(y),ne,flush=True)
    except Exception:
        (FIT/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(D/'exit.json')['complete'];FIT.mkdir();st=time.monotonic();ok=False
    save(FIT/'start.json',dict(utc=old.m.utc(),pins=pin([E/'contract.json',Path(__file__),D/'start.json',D/'exit.json',
        ROOT/'src/rfl_conditional_bundle_credit_v364/__init__.py',*sorted(D.glob('*.npz'))])))
    try:
        with ProcessPoolExecutor(max_workers=C['fit_workers']) as p0:list(p0.map(one,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (FIT/f'{i}.json').exists()];save(FIT/'exit.json',dict(complete=ok and len(done)==8,done=done,seconds=time.monotonic()-st))
if __name__=='__main__':main()
