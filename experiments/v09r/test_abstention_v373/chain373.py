"""Within the proposed-and-retained whole, remove ONLY last wave's extra factual tickets; hold common and prior history fixed.
Use the actual next ordinary field and never fill a missing announcement for a counterfactual extra purchase.
"""
from read373 import *
sys.path.insert(0,str(E.parents[2]/'src'));import rfl_test_abstention_v373 as alg
def one(args):
    path,i,waves=args;world=Path(path)/str(i);tot=defaultdict(Counter);ex=[]
    for w in range(waves-1):
        decision=read(world/f'{w:03}_adopt.json')
        use=[(k,a) for k in K for a in AR[1:] if decision[k+'_'+a+'_live']>0]
        if not use:continue
        final=load(world/f'{w:03}_fit1.npz');dd=world/f'{w+1:03}_field_0';f=load(dd/'before.npz');mv=load(dd/'actions.npz');raw=load(dd/'raw.npz');y=raw['y'];past=[]
        for part in (0,1):
            p=world/f'{w:03}_practice_{part}';h=load(p/'before.npz');s=load(p/'actions.npz');o=load(p/'raw.npz');target=np.zeros(len(h['root']),int);target[o['rows']]=o['y'];past.append((h,s,target))
        for k,a in use:
            pre=k+'_'+a+'_';A=final[pre+'A'].copy();r=final[pre+'r'].copy();counts=Counter();tickets=[]
            for h,s,target in past:
                extra=h[pre+'added'];aa=s[k+'_'+a];a0=h[k+'_a0'];did=extra&(aa!=a0);delta=(aa.astype(int)-a0.astype(int))*target
                z=h[k+'_z'][did];A-=z.T@z;r-=z.T@(delta[did]-h[k+'_m0'][did]);counts.update(extra=int(extra.sum()),switched=int(did.sum()),improved=int((did&(delta>0)).sum()),harmed=int((did&(delta<0)).sum()))
                for j in np.flatnonzero(did):tickets.append([int(h['root'][j]),int(s['notice'][j]),int(delta[j])])
            w0=np.linalg.solve(A,r);w1=final[pre+'new'];z=f[k+'_z'];b=f[k+'_b'];m0=f[k+'_m0']
            g0=alg.gate(z,m0,b,w0);g1=alg.gate(z,m0,b,w1);q=alg.plan(g1,f['coin'],C['price'],C['slate']);assert np.array_equal(q,f[pre+'live_ask'])
            counter=alg.plan(g0,f['coin'],C['price'],C['slate']);came=q&~counter;gone=counter&~q
            base=f[k+'_a0'];act=mv[k+'_'+a+'_live'];d=(act.astype(int)-base.astype(int))*y;t=tot[k+'/'+a]
            t.update(accepted_with_next=1,next_eligible=len(q),new_purchases=int(came.sum()),stopped_purchases=int(gone.sum()),new_switch=int((came&(act!=base)).sum()),new_better=int((came&(d>0)).sum()),new_worse=int((came&(d<0)).sum()),unknown_notice_for_stopped=int((gone&(mv['notice']<0)).sum()))
            for sign in (1,-1):
                jj=np.flatnonzero(came&~f[k+'_inherit_ask']&(d==sign))
                if len(jj) and not any(e['k']==k and e['arm']==a and e['gain']==sign for e in ex):
                    j=int(jj[0]);ex.append(dict(source=i,k=k,arm=a,gain=sign,adopted_wave=w,trial_margin_ticks=decision[pre+'live'],recent_extra=dict(counts),switched_probe_receipts=tickets,field_wave=w+1,root=int(f['root'][j]),price=C['price'],estimate_without_that_batch=float(g0[j]),deployed_estimate=float(g1[j]),would_buy_without_batch=bool(counter[j]),did_buy=bool(q[j]),notice=int(mv['notice'][j]),unassisted_action=int(base[j]),executed_request=int(act[j]),goal=int(f['goal'][j]),two_terminal=[int(raw['z0'][j]),int(raw['z1'][j])]))
    return tot,ex
def main():
    w=read(R/'exit.json')['waves'];tot=defaultdict(Counter);ex=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for t,old in pool.map(one,((str(R),i,w) for i in C['sources'])):
            for k,c in t.items():tot[k].update(c)
            ex+=old
    save(O/'practice_to_action.json',dict(aggregate=tot,examples=ex,limit='Fixed actual adoption, intervention removes only the latest two panels of extra tickets; it is not a rerun of the treatment-selection experiment.'))
if __name__=='__main__':main()
