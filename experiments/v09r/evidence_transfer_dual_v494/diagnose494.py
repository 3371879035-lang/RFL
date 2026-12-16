"""Exploratory only, after frozen STOP_A; no actions or new simulator calls."""
from audit494 import read,raw,sha,ci,center
import numpy as np
assert sha("RESULTS.json")=="a71edeaaf3a560e11399b9059b469101c550f70b330e13a2ce08e1b2a91709bc"
rows=raw("A.plan")
grades=raw("A.grade")
details=read('RESULTS.json')['A']['details']
def compare(old,new,subset):
    arr=[]
    for p,(y,_),z in zip(rows,grades,details,strict=True):
        if old not in p['pred'] or not subset(z):continue
        f=p['f']
        x,h=[p['pred'][k][f,2] for k in (old,new)]
        d=center(h-x)
        t=y[:,f,2].astype(float)
        r=center(t-x)
        s=2*(r*d).mean()
        m=(d*d).mean()
        j,k=x.argmax(),h.argmax()
        u=t[:,k]-t[:,j]
        arr.append([s,m,s-m,j!=k,(u>0).sum(),(u<0).sum(),u.sum()/24,(r.mean(0)**2).mean()])
    a,b,c,l,w,f,t,h=np.array(arr).T
    return dict(n=len(c),align=a.mean(),move=b.mean(),gain=ci(c),changes=int(l.sum()),rescued=int(w.sum()),harmed=int(f.sum()),top=ci(t),win=int((t>0).sum()),loss=int((t<0).sum()),ties=int(((t==0)&(l>0)).sum()))
panels={'all':lambda z:True,'failure':lambda z:z['fail'],'success':lambda z:not z['fail'],'trigger':lambda z:z['activated'],'no_trigger':lambda z:not z['activated'],'match':lambda z:'Mismatch' in z['scores'],'no_match':lambda z:'Mismatch' not in z['scores']}
for i in range(3):panels[str(i)]=lambda z,i=i:z['law']==i
res={arm:{k:compare(arm,'Full',cond) for k,cond in panels.items()} for arm in ('Pre','Summary')}
res['other']={a+b:compare(a,b,panels['all']) for a,b in [('Pre','Summary'),('Mismatch','Full'),('StrongPre','StrongFull'),('Repeat','Full')]}
res['DID']={}
for what in ['relative','top']:
 def metric(z):
    s=z['scores']
    def delta(a,b):return (s[a][what]-s[b][what])*(1 if what=='relative' else -1/24)
    return delta('Pre','Full')-delta('StrongPre','StrongFull')
 res['DID'][what]=ci([metric(z) for z in details])
if __name__=='__main__':
 import json
 print(json.dumps(res,indent=1))
