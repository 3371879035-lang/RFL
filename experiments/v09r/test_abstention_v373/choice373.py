"""What determined the actual next experiment? Remove only one already observed practice block, keep the next public slate fixed."""
from read373 import *
sys.path.insert(0,str(E.parents[2]/'src'))
import rfl_test_abstention_v373 as alg
def mem_from(p,k):
    t=k+'_test_';A=p[t+'A'];r=p[t+'r'];n,nz,pn,pz=p[t+'counts']
    m=alg.RevisableGate(len(r),C['ridge'],pn,pz);m.A=A;m.r=r;m.w=np.linalg.solve(A,r);m.inv=np.linalg.inv(A);m.seen=n;m.nz=nz;return m
def from_scores(v,r,b,free,coins):
    return free[np.lexsort((coins[free],-b[free],-r[free],-v[free]))[0]]
def worker(args):
    root,i,w=args;root=Path(root)/str(i);rows=[];change=[];hcases=[]
    for j in range(w):
        entry=load(root/f'{j:03}_entry.npz');fit0=load(root/f'{j:03}_fit0.npz')
        for ph in range(2):
            d=root/f'{j:03}_practice_{ph}';f=load(d/'before.npz');mv=load(d/'actions.npz');out=load(d/'raw.npz')
            n=len(f['root']);y=np.zeros(n,int);y[out['rows']]=out['y']
            for k in K:
                z=f[k+'_z'];m0=f[k+'_m0'];b=f[k+'_b'];already=f[k+'_common'];lot=f['lottery'];a0=f[k+'_a0']
                v=f[k+'_test_value'];var=f[k+'_test_variance'];den=f[k+'_test_declines'];actual=f[k+'_test_added'];before=mem_from(entry,k);at=before if ph==0 else mem_from(fit0,k)
                for arm in AR[1:]:
                    prefix=k+'_'+arm+'_';added=f[prefix+'added'];g=alg.gate(z,m0,b,entry[prefix+'live']);a=mv[k+'_'+arm];dd=(a.astype(int)-a0.astype(int))*y
                    for nm,sl in [('below_price',g<=C['price']),('quota',g>C['price'])]:
                        ix=added&sl;rows.append(dict(source=i,wave=j,part=ph,k=k,arm=arm,why_skipped=nm,tickets=int(ix.sum()),zero_leverage=int((ix&(b==0)).sum()),active_changes=int((ix&(a!=a0)).sum()),good=int((ix&(dd>0)).sum()),bad=int((ix&(dd<0)).sum())))
                c=Counter()
                for start in range(0,n,C['slate']):
                    sl=slice(start,start+C['slate']);ch=np.flatnonzero(actual[sl])
                    if not len(ch):continue
                    fr=np.flatnonzero(den[sl]&~already[sl]);act=int(ch[0]);coins=lot[sl];bb=b[sl];vi,ri=alg.test_scores(z[sl],m0[sl],bb,den[sl],at,C['price'])
                    assert np.allclose(vi,v[sl],atol=1e-10) and np.allclose(ri,var[sl],atol=1e-10)
                    assert act==from_scores(v[sl],var[sl],bb,fr,coins)
                    maxb=fr[np.lexsort((coins[fr],-bb[fr]))[0]];c['purchased']+=1;c['positive_simulated_value']+=int(v[sl][act]>0);c['variance_only_positive']+=int(v[sl][act]==0 and var[sl][act]>0)
                    c['would_pick_different_than_same_pool_leverage']+=int(act!=maxb);c['single_available']+=int(len(fr)==1)
                    if ph==1:
                        v0,r0=alg.test_scores(z[sl],m0[sl],bb,den[sl],before,C['price']);old=from_scores(v0,r0,bb,fr,coins);replaced=act!=old;c['next_ticket_changed_by_prior_panel']+=int(replaced)
                        if replaced:
                            an=start+act;oldj=start+old;delta=(int(mv[k+'_test'][an])-int(a0[an]))*y[an]
                            c['changed_question_actual_switch']+=int(mv[k+'_test'][an]!=a0[an]);c['changed_question_good']+=int(delta>0);c['changed_question_bad']+=int(delta<0)
                            if delta and not any((d['k'],d['realized'])==(k,int(delta)) for d in hcases):
                                hcases.append(dict(source=i,wave=j,paid_root=int(f['root'][an]),would_have_chosen_root=int(f['root'][oldj]),k=k,realized=int(delta),before_ridge_switches=int(before.seen),after_ridge_switches=int(at.seen),notice=int(mv['notice'][an]),initial_request=int(a0[an]),after_request=int(mv[k+'_test'][an]),two_terminal=[int(out['z0'][np.flatnonzero(out['rows']==an)[0]]),int(out['z1'][np.flatnonzero(out['rows']==an)[0]])]))
                change.append(dict(source=i,wave=j,part=ph,k=k,**{key:c[key] for key in ['purchased','positive_simulated_value','variance_only_positive','would_pick_different_than_same_pool_leverage','single_available','next_ticket_changed_by_prior_panel','changed_question_actual_switch','changed_question_good','changed_question_bad']}))
    return rows,change,hcases
def main():
    w=read(R/'exit.json')['waves'];rows=[];ch=[];e=[]
    with ProcessPoolExecutor(max_workers=8) as pool:
        for a,b,c in pool.map(worker,((str(R),i,w) for i in C['sources'])):rows+=a;ch+=b;e+=c
    csvout(O/'declined_practice.csv',rows);csvout(O/'next_question.csv',ch)
    save(O/'choice.json',dict(eligibility=sumkeys(rows,['k','arm','why_skipped'],list(rows[0])[6:]),changes=sumkeys(ch,['k','part'],list(ch[0])[4:]),witnesses=e))
if __name__=='__main__':main()
