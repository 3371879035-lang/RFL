"""Pilot-only independent arithmetic."""
from pathlib import Path
import sys,os
from itertools import combinations
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'base'))
from audit529 import read,raw,check,save,sha,ci
from verifyA import verify_episode,compare
from verifyPost import confirm
from verifyEnd import check_programs
import numpy as np
names=['base','pair']
def test():
 roots=read('base/roots.json')
 assert roots==read('pair/roots.json')
 check('test.lock')
 assert check('test.seal')<=read('test.open')['time']<check('test.finish') and read('test.open')['seal']==sha('test.seal')
 locks=[];weights={}
 for k in names:
  os.chdir(here/k)
  for path in ['pilot.lock','fork.lock','terminal.lock','cv.fit','post.finish','S.finish','mix.finish']:check(path)
  locks.append(read('fork.lock')['files'])
  for i,u in enumerate([400,800,1250]):
   data=read(f'training{i}.json')
   assert len(data)==3 and all(a['params']==240496 and a['seed']==529 and a['updates']==u for a in data)
   if i==2:assert all(a['local_steps']==1250*(k=='pair') for a in data)
  sel=read('selection.json')
  assert sel['updates_per_fit']==360 and len(set(tuple(v) for v in sel['counts'].values()))==1
  weights[k]=dict(np.load('active/post.npz'))
 os.chdir(here)
 assert all(h==locks[1][f] for f,h in locks[0].items() if f!='choice.json')
 general=raw('Transfer.plan');g=raw('Transfer.grade')
 assert len(general)==len(g)==256 and [v['r'] for v in general]==roots['pilotTransfer']
 tall={k:{a:[] for a in ['Full','StrongFull','Summary','Pre','Mismatch']} for k in names}
 for h,y in zip(general,g):
  sc=compare(h,y)['scores']
  for a in tall['base']:
   if a not in sc:continue
   tall['base'][a].append([sc[a]['relative'],sc[a]['top']])
   p=h['other'][dict(Pre='FullPre',Mismatch='FullMismatch').get(a,a+'Full')][h['f'],2]
   v=y[0][:,h['f'],2];e=p-v
   tall['pair'][a].append([np.mean((e-e.mean(1,keepdims=True))**2),v[:,p.argmax()].sum()])
 report={}
 for k in names:
  report[k]={a:dict(n=len(v),mse=np.mean(v,0)[0],top=int(np.sum(v,0)[1])) for a,v in tall[k].items()}
 change=np.array(tall['pair']['Full'])-np.array(tall['base']['Full'])
 general_ok=bool(change[:,0].sum()<=0 and change[:,1].sum()>=0)
 plans=raw('Chain.plan');grades=raw('Chain.grade')
 assert len(plans)==len(grades)==1024 and [h['r'] for h in plans]==roots['pilotChain']
 rows=[]
 for h,y in zip(plans,grades):
  o=h['o'];verify_episode(o,())
  if o['bit']!=0:assert not y;continue
  assert [t for t,c in y]==list(range(701,733))
  Q=h['Q'];check_programs(o,Q)
  for t,c in y:
   for q,v in c.items():verify_episode(v,q)
  groups={}
  for i,((a,j,l,u,d),) in enumerate(Q):
   if (l,u)!=(-100,100):groups.setdefault((a,d),[]).append(i)
  ids=[sorted(set(j for b in ['baser','pairr'] for j in sorted(ix,key=lambda j:-h['chains'][b]['first'][j])[:2])) for ix in groups.values()]
  assert [v for v in ids if len(v)>1]==h['ids']
  row=dict(root=h['r'])
  for k in names:
   for a in 'rsd':
    c=h['chains'][k+a];q=c['a'];f=c['final'];v=c['v'];verify_episode(v,q)
    assert Q[np.argmax(c['first'])]==q and c['menu'][c['pick']]==f
    partial=v['bit'] in [1,2] and v['executed']!=o['executed']
    if partial:confirm(c,c['raw'],c['menu'],v['bit'],weights[k][a])
    else:
     p=c['raw'];scores=np.where(p[:,2]>=p[0,2],p[:,9],-np.inf);scores[0]=0
     assert scores.argmax()==c['pick']
    z=np.array([[cache[t]['bit'] for t in (q,f)] for _,cache in y])==3
    row[k+a]=dict(part=partial,A=z[:,0].sum(),F=z[:,1].sum(),rescue=(~z[:,0]&z[:,1]).sum(),harm=(z[:,0]&~z[:,1]).sum())
   pred=1/(1+np.exp(-np.clip(h['chains'][k+'r']['first'].astype(float),-30,30)))
   def error(I):
    b={j:pred[j]-np.mean([c[Q[j]]['bit']==3 for _,c in y]) for j in I}
    return np.mean([(b[i]-b[j])**2 for i,j in combinations(I,2)])
   row[k]=np.mean([error(t) for t in h['ids']])
  rows.append(row)
 def arr(k,a,f='F'):return np.array([r[k+a][f] for r in rows])
 def result(k):
  r=arr(k,'r');mask=arr(k,'r','part')
  return dict(roots=len(r),mse=np.mean([z[k] for z in rows]),local=mask.sum(),hold=ci((r-arr(k,'r','A'))[mask]/32),
    totals={a:{f:arr(k,a,f).sum() for f in ['A','F','rescue','harm']} for a in 'rsd'},
    chain_s=int(sum(r-arr(k,'s'))),chain_d=int(sum(r-arr(k,'d'))))
 a,b=map(result,names)
 eligible=bool(b['mse']<a['mse'] or b['hold']['mean']>a['hold']['mean'] or b['chain_d']>a['chain_d'] or b['chain_s']>a['chain_s'])
 return dict(pair=eligible and general_ok,general_ok=general_ok,chain_ok=eligible,chain=[a,b],local_error_decrease=ci([v['base']-v['pair'] for v in rows]),transfer=report,transfer_improvement=[ci(-change[:,0]),ci(change[:,1]/24)])
if __name__=='__main__':
 report=test();save('result.json',report);print('SCOPE',report)
