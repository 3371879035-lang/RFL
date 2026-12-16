"""Fit a support-preserving correction from previous paid intervention evidence, before fresh replication."""
from amend448 import Amendment, Planner, feature
from learner448 import load_data
from world448 import *
def reweight(p,coef,eta):
    x=np.asarray(p)*np.exp(float(eta)*coef)
    return x/x.sum(-1,keepdims=True)
def rootw(rt):
    _,i,n=np.unique(rt,return_inverse=True,return_counts=True)
    return 1./n[i]
def counts(ch):
    return np.stack([(ch//3==k).mean(1) for k in range(6)],-1)
def main():
    out=ROOT/'odds';out.mkdir();start=time.time()
    wr(out/'start.json',dict(utc=start,files={s:dig(ROOT/s) for s in ('CALIBRATION.md','odds448.py','replicate448.py','score_replicate448.py','active_a/done.json','active_b/done.json','basis/lock.json','amendment/lock.json')}))
    d=load_data('active_a',('rt','X','q','c','s','reserve','check','F','after'));net=Planner('basis');old_node=Amendment();info=old_node.info;use=[]
    for x,q,c,s,F in zip(d['X'],d['q'],d['c'],d['s'],d['F']):
        H=net.context(x,F);wp,_=net.update(H,q,c,s);fe=feature(H,q,c,s,wp)
        use.append((fe[info['col']]>info['threshold'])==info['right'])
    use=np.asarray(use);assert int(use.sum())==info['condition_count']
    p=d['after'];y=counts(d['check']);rw=rootw(d['rt']);coef=np.zeros_like(old_node.delta)
    for q in EDGE:
        ok=use&(d['reserve']==q);w=rw[ok];n=w.sum()
        obs=np.einsum('n,njc->jc',w,y[ok]);exp=np.einsum('n,njc->jc',w,p[ok]);prior=12*exp/n
        coef[q]=np.log((obs+prior)/(exp+prior))
    np.savez_compressed(out/'ratio.npz',coef=coef)
    d=load_data('active_b',('rt','rev_pred','rev_on','check','reserve'));ok=d['rev_on'].astype(bool);hold=d['reserve'][ok]
    i=np.arange(len(hold))[:,None];c=np.array([relevant(int(q)) for q in hold]);p=d['rev_pred'][ok,0][i,c];y=counts(d['check'][ok])[i,c];v=coef[hold[:,None],c];w=rootw(d['rt'])[ok];w=w/w.sum()
    def slope(eta):return float(w@(np.sum((reweight(p,v,eta)-y)*v,-1).mean(-1)))
    if slope(0)>=0:eta=0.
    elif slope(1)<=0:eta=1.
    else:
        l,h=0.,1.
        for _ in range(40):
            mid=(l+h)*.5
            if slope(mid)>0:h=mid
            else:l=mid
        eta=(l+h)*.5
    finish=dict(utc=time.time(),data=dig(out/'ratio.npz'),eta=eta,A_views=int(len(use)),A_active=int(use.sum()),B_views=int(len(ok)),B_active=int(ok.sum()),slope_at_0=slope(0),slope_at_1=slope(1),seconds=time.time()-start,action_head_unchanged=True)
    wr(out/'lock.json',finish);print(enc(finish))
if __name__=='__main__':main()

