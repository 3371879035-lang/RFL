"""Matched condition ablations; other-lineage fits only, no blind/B access."""
from base363 import *
from torch.nn import functional as F
from copy import deepcopy
def arrays(f):
    with np.load(f) as z:return {k:z[k] for k in z}
def fit(i):
    try:
        setup_cpu();rng=np.random.default_rng(C['train_seed']+i)
        torch.manual_seed(C['train_seed']+i)
        initial=ScopeGate(C['hidden'],C['embed']);nets={k:deepcopy(initial) for k in C['learn']}
        opts={k:torch.optim.AdamW(net.parameters(),lr=C['learning_rate'],weight_decay=C['weight_decay']) for k,net in nets.items()}
        other=[v for v in C['sources'] if v!=i];rc={};bk={}
        for j in other:
            for b in range(8):
                rc[j,b]=arrays(D/f'{j}_{b}_receiver.npz')
                for w in range(C['waves']):bk[j,b,w]=arrays(D/f'{j}_{b}_{w}.npz')
        groups=list(bk);epochs=[];total=Counter()
        for epoch in range(C['epochs']):
            hist={k:np.zeros(3) for k in nets};seen=Counter()
            for g in rng.permutation(len(groups)):
                key=groups[g];a=bk[key];r=rc[key[:2]]
                ii=rng.choice(len(r['m']),size=min(C['whole_minibatch'],len(r['m'])),replace=False)
                m=tensor(r['m'][ii]);delta=tensor((r['h'][ii]@a['donor_h'].T)*a['coef'][None,:])
                mg=tensor(r['m'][ii]+r['h'][ii]@a['Wv'])
                whole=(tensor(r['x'][ii]),tensor(a['xd']),tensor(a['e']),m,mg,delta)
                y=tensor(r['y'][ii]);seen.update(whole=len(ii),whole_nonzero=int((r['y'][ii]!=0).sum()),groups=1)
                sz=min(C['pair_minibatch'],len(a['b']));pair=None
                if sz:
                    j=rng.choice(len(a['b']),size=sz,replace=False);ii2=a['rj'][j];jj=a['tj'][j]
                    delta2=(r['h'][ii2]*a['single'][jj]).sum(1)
                    m2=r['m'][ii2]+r['h'][ii2]@a['pre_Wv']
                    pair=(tensor(r['x'][ii2]),tensor(a['xd'][int(a['offset'])+jj]),tensor(a['single_e'][jj]),tensor(m2),tensor(delta2))
                    yy=tensor(a['b'][j]);seen.update(pairs=sz,help=int((a['b'][j]>0).sum()),hurt=int((a['b'][j]<0).sum()))
                for k,net in nets.items():
                    pred=joint(net,k,*whole);whole_loss=(y.abs()*F.softplus(-y*pred)).mean()
                    pair_loss=F.softplus(-yy*net(*pair,k,paired=True)).mean() if pair is not None else pred.sum()*0.
                    loss=whole_loss+C['lambda_pair']*pair_loss
                    opts[k].zero_grad();loss.backward();opts[k].step()
                    hist[k]+=[whole_loss.item(),pair_loss.item(),loss.item()]
            epochs.append(dict(epoch=epoch+1,seen=seen,loss={k:(v/len(groups)).tolist() for k,v in hist.items()}));total.update(seen)
        for k,net in nets.items():torch.save(net.state_dict(),FIT/f'{i}_{k}.pt')
        save(FIT/f'{i}.json',dict(i=i,other=other,contexts=len(groups),parameters_per_net=sum(p.numel() for p in initial.parameters()),
            updates_per_net=total['groups'],seen_per_net=total,epochs=epochs))
        print('fit',i,total,flush=True)
    except Exception:
        (FIT/f'{i}_failure.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    assert read(D/'exit.json')['complete'];FIT.mkdir();st=time.monotonic();ok=False
    save(FIT/'start.json',dict(utc=old.m.utc(),pins=pin([Path(__file__),E/'contract.json',E/'MODEL.md',
        ROOT/'src/rfl_conditional_lesson_recipient_v363/__init__.py',D/'start.json',D/'exit.json',*sorted(D.glob('*.npz'))])))
    try:
        with ProcessPoolExecutor(max_workers=C['workers']) as pool:list(pool.map(fit,C['sources']))
        ok=True
    finally:
        done=[i for i in C['sources'] if (FIT/f'{i}.json').exists()]
        save(FIT/'exit.json',dict(complete=ok and done==C['sources'],done=done,seconds=time.monotonic()-st))
if __name__=='__main__':main()
