"""Descriptive comparison only. Does NOT identify a training effect."""
from stats528 import *
from collections import Counter
def cv(path):
 rows={a:[] for a in 'rsd'}
 for rep in range(1,4):
  p=path/f'rep{rep}'
  for g,tg in zip(raw(p/'cv.plan'),raw(p/'cv.grade'),strict=True):
   arm=g['arm'];a=g['a'];q=g['q'];axis=g['v']['bit']
   assert q[:2]==[a,()] and len(q)==16 and all(q[i+1]==a+q[i] for i in range(2,16,2))
   y=tg[0];A=y[:,:1];f=y[:,3::2]
   harm=(A==3)&(f!=3);gain=(A!=3)&(f==3)
   risk=((A&axis)!=0)&((f&axis)==0)
   rows[arm].append([int(g['l']==0),axis==2,(A==3).mean(),gain.mean(),harm.mean(),risk.mean(),float((gain.sum(0)-harm.sum(0)).max()>0)])
 out={}
 for a,ls in rows.items():
  v=np.array(ls)
  for label,l in [('all',v),('self',v[v[:,0]==1])]:
   out[a+'_'+label]=dict(n=len(l),means=dict(zip(['own','integrity','Adual','rescue','break','risk','any_beneficial_AB'],l.mean(0))))
 return out
if __name__=='__main__':
 p=Path('../code2_resolve_formal_rfl_v530/dev')
 v={'529':cv(Path('../axis_scope_formal_rfl_v529')),'530':cv(p)}
 save('distribution.json',v)
 for k,a in v.items():print(k,a['r_all'],a['r_self'],a['s_self'])
