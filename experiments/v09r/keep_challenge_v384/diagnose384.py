"""Can any reweighting of these frozen rival explanations recover a missed repair? Diagnostic only, never an action prior."""
from pathlib import Path
import json,itertools
from collections import Counter,defaultdict
import numpy as np
from learn384 import winner,CATS
E=Path(__file__).resolve().parent
def js(p):return json.loads(p.read_bytes())
def check(root):
    cfg=js(root/'start.json')['cfg'];rows={};tot=defaultdict(Counter);ex={}
    for i in cfg['sources']:
        rows[i]=defaultdict(Counter)
        for j in range(cfg['blind_panels']):
            d=root/str(i)/f'{j:03}_blind'
            with np.load(d/'predictions_before_outcomes.npz') as q,np.load(d/'terminal.npz') as z,np.load(d/'before.npz') as b:
                for k in 'UT':
                    t=k+'_';el=q[t+'elig'];nom=q[t+'ob3'][el,9];raw=z[t+'measured_z'];base=z[t+'base_z'][el,None];g=b['goal'][el,None];ids=b['root'][el];Y=np.where((base&~raw)!=0,-1,((~base & raw & g)!=0).astype(int));ii=np.arange(len(el));good=Y>0;have=good.any(1);n=len(el)
                    get=lambda a:np.where(a<0,0,Y[ii,np.maximum(a,0)])
                    for arm in ('focus','uniform'):
                        ss=t+arm+'_';p=q[ss+'pre']@CATS;f=q[ss+'post']@CATS;choice=q[ss+'candidate'];lo=np.minimum(p,f);hi=np.maximum(p,f)
                        cannotpos=have&~((hi>0)&good).any(1);att=np.zeros(n,bool)
                        for a in range(4):
                            dv=lo.copy();dv[:,a]=hi[:,a];att|=(winner(dv,nom)==a)&good[:,a]
                        brute=np.zeros(n,bool)
                        for mask in itertools.product((0,1),repeat=4):brute|=get(winner(np.where(np.asarray(mask),p,f),nom))>0
                        assert np.array_equal(att,brute) and not np.any((get(choice)>0)&~att)
                        rescued=get(choice)>0;c=rows[i][t+'family_'+arm];c.update(rescuable=int(have.sum()),rescued=int(rescued.sum()),attainable_but_missed=int((att&~rescued).sum()),all_rescue_scores_nonpositive=int(cannotpos.sum()),outranked_even_at_best_weight=int((have&~att&~cannotpos).sum()))
                        ix=np.flatnonzero(cannotpos)
                        if len(ix) and (t+arm) not in ex:
                            h=int(ix[0]);ex[t+arm]=dict(source=i,root=int(ids[h]),goal=int(g[h,0]),default=int(nom[h]),keep_result=int(base[h,0]),tested_results=raw[h].tolist(),p_net=p[h].tolist(),q_net=f[h].tolist(),selected=int(choice[h]))
                    for a,bn in [('focus','history'),('focus','uniform')]:
                        A=q[t+a+'_candidate'];B=q[t+bn+'_candidate'];diff=get(A)-get(B);cats={'stayed':(A<0)&(B<0),'started':(A>=0)&(B<0),'stopped':(A<0)&(B>=0),'different':(A>=0)&(B>=0)&(A!=B),'same_change':(A>=0)&(B>=0)&(A==B)}
                        assert sum(int(v.sum()) for v in cats.values())==n
                        for key,b0 in cats.items():
                            dd=diff[b0];rows[i][t+a+'_'+bn+'_'+key].update(n=len(dd),better=int((dd>0).sum()),worse=int((dd<0).sum()),net=int(dd.sum()))
        for k,c in rows[i].items():tot[k].update(c)
    with (root/'rival_limits.json').open('x',encoding='utf8') as f:json.dump(dict(summary=tot,sources=rows,examples=ex,scope='Finite, frozen action menu, allow hindsight independent convex weight per action/case, brute-verified 16 corners. Not an available deployed choice, and does not show the environment is unsolvable.'),f,ensure_ascii=False,indent=2)
if __name__=='__main__':
    import sys
    check(E/(sys.argv[1] if len(sys.argv)>1 else 'run1'))
