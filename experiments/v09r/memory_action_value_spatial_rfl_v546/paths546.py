"""Only after STOP, development interventions without any new grades or fits."""
import stage546 as Stage
from train546 import *
from audit546 import ci,loss
def init():
 Stage.init('dev')
def one(z):
 j,i=z;r=root(DEV,20+j,i)
 w,cfg=Stage.models['r']
 policy=[u['mode'] for u in cfg['memory']['rules']]
 c=W.context(r);o=W.incumbent(c)
 if j==1:M,old,_,_=block(c,0,o,[],0,'r',(w,cfg))
 variants={}
 for mode in ('deployed','always','local','adaptive'):
  p=tuple(policy if mode=='deployed' else [mode]*2)
  if p in variants:continue
  for rule,u in zip(cfg['memory']['rules'],p):rule['mode']=u
  if j==1:
   h=M;v=[]
   for b in range(1,6):
    h,q,tr,_=block(c,10000*b,old,h,b,'r',(w,cfg));v.append(loss(tr))
  else:
   h=[];v=[]
   for b,sh in enumerate(shifts(r,8,i)):
    c=W.context(r,0,sh)
    h,q,tr,_=block(c,10000*b,W.incumbent(c),h,b,'r',(w,cfg));v.append(loss(tr))
  variants[p]=v
 for rule,u in zip(cfg['memory']['rules'],policy):rule['mode']=u
 return dict(r=r,**{k:variants[tuple(policy if k=='deployed' else [k]*2)] for k in ('deployed','always','local','adaptive')})
if __name__=='__main__':
 assert rd('RESULTS.json')['status'].startswith('STOP')
 result={}
 with Pool(11,initializer=init) as pool:
  for j in (1,2):
   ledger=[]
   for i,(v,x) in enumerate(zip(pool.map(one,[(j,i) for i in range(512)],chunksize=3),Stage.readlog(Path(f'dev/commit{j}.gz')),strict=True)):
    assert v['r']==x['r' if j==1 else 'root'] and v['deployed']==[loss(tr) for q,tr in x['keep' if j==1 else 'r']]
    v['clear']=[loss(tr) for q,tr in x['clear' if j==1 else 'c']]
    ledger.append(v)
    if i%128==127:stamp(j,i+1)
   result[j]=dict(rows=ledger)
   for split,rows in [('all',ledger),('seen',ledger[1::2]),('held',ledger[::2])]:
    result[j][split]={k+'_vs_'+other:ci([sum(d[other])-sum(d[k]) for d in rows]) for k in ('local','always','adaptive','deployed') for other in ('clear','always','local','adaptive')}
 put('path_effects.json',result)

