"""Do submitted actions and truly executed actions agree? Compare using actual stored trajectory indices 1,2."""
from pathlib import Path
import json,gzip,numpy as np
from collections import Counter
E=Path(__file__).resolve().parent;root=E/'run1';js=lambda p:json.loads(p.read_bytes());cfg=js(root/'start.json')['cfg'];cnt={k:Counter() for k in ('U','T')};ex={}
for i in cfg['sources']:
 for w in range(cfg['blind_panels']):
  d=root/str(i)/f'{w:03}_blind'
  with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as fi:r={(h,e,a):[zz,tr[1][2],tr[2][2]] for h,e,a,zz,tr in map(json.loads,fi)}
  with np.load(d/'before.npz') as b,np.load(d/'before_new_read.npz') as s,np.load(d/'issued_before_successor.npz') as u,np.load(d/'reached_issued.npz') as l,np.load(d/'observed.npz') as z:
   for k in ('U','T'):
    t=k+'_';g=cnt[k];es=s[t+'early'];mp={}
    for f in (0,1):
     pre=t+str(f)+'_';ids=l[pre+'ids']
     if not len(ids):continue
     nat=l[pre+'natural'];res=l[pre+'response'];ob=l[pre+'obs']
     for j,h in enumerate(ids):
      for c in (0,1) if not f else (2,):
       m=int(nat[j] if c==0 else res[j]);e=int(es[h])^f;key=(h,e,m)
       if z[t+'z'][h,c]<0:continue
       zz,e1,e2=r[key];assert zz==z[t+'z'][h,c];b1=int(b['offer'][h] if e else b['arr'][h,9]);b2=int(ob[j,9] if m==0 else m-1);mp[h,c]=(e1,e2,b1,b2)
    for name in ('active','random'):
     paid=u[t+name+'_query'];a=u[t+name+'_cmd'];x=u[t+'free_cmd']
     for h in np.flatnonzero(paid):
      y,v,b1,b2=mp[h,a[h]];oy,ov,ob1,ob2=mp[h,x[h]];g.update({name+'_reads':1,name+'_actual_early':int(y!=oy),name+'_actual_late_only':int(y==oy and v!=ov),name+'_both_same':int(y==oy and v==ov),name+'_any_submit_vs_actual':int((y,v)!=(b1,b2) or (oy,ov)!=(ob1,ob2))})
     for h in np.flatnonzero(b['root']==792330722):
      if i==7 and k=='U' and name=='active':ex[name]=[mp[h,c] for c in range(3)]
out=dict(by_origin=cnt,source7_U_example=ex,note='Differences compare actual trace.step actions t1 and t2; equality of those two actions is not a proof the entire task is identical outside the specified comparison.')
with (root/'executed_actions.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
print(out)
