"""Audit only recorded arrays, exposure, sealed actions and grades. No policy or environment imports."""
import os,contextlib
from audit521 import *
from verifyA import traincheck
from verifyCV import verify_cv
from verifyScope import verify as scopecheck
from verifyCross import check_summary
from verifyPost import audit_post
from verifyT import mixcheck
import metrics521,variance521
REPS=('rep1','rep2','rep3')
@contextlib.contextmanager
def at(d):
 old=Path.cwd()
 try:
  os.chdir(d);yield
 finally:os.chdir(old)
def coverage():
 data=raw('axes.pkl')
 assert [i[0] for i in data]==read('roots.json')['ceiling']+read('extra.json')
 cnt=np.zeros((3,30,2),int)
 for _,stats,items in data:
  for k,n in stats:cnt[k]+=n
 tab=read('coverage.json');assert np.array_equal(cnt,tab['counts'])
 for k in '012':
  x=cnt[int(k)];b=x.reshape(10,3,2).sum(1);p=(b[:,1]+.5)/(b.sum(1)+1)
  assert np.allclose(tab['baseline'][k],p)
  assert np.allclose(tab['table'][k],(x[:,1]+np.repeat(p,3))/(1+x.sum(1)))
 return tab
def history(rep):
 design=read('design.json')[rep]
 with at(rep):
  print('Recomputing',rep,flush=True)
  for k in ['lockE.json','lockP.json','training.lock','final.lock','align.lock','summary.lock','post.lock']:check(k)
  cfg=read('roots.json')
  assert cfg==design['roots'] and read('extra.json')==design['extra']
  assert read('replica.json')['seed']==design['seed']
  for k in range(3):
   rr=read('training%d.json'%k)
   assert all(q['seed']==design['seed'] for q in rr)
   if k==2:assert all(q['scope_steps']==1250 and q['scope_weight']==.10 for q in rr)
  a=traincheck(cfg);a.update(isolation=verify_cv(),post=audit_post(cfg),mix=mixcheck(cfg),summary=check_summary(cfg),scope=scopecheck(cfg))
  coverage()
  return a
def validate_roots(m):
 d=read('design.json')
 assert [d[k]['seed'] for k in REPS]==[501,502,503]
 ids=sum(m.values(),[])+sum(read('space_roots.json').values(),[])+read('extra.json')+sum(d['hold'].values(),[])
 for k in REPS:
  ids+=sum(d[k]['roots'].values(),[])+d[k]['extra']
  assert len(d[k]['roots']['fit'])==1024
 assert len(ids)==len(set(ids)) and min(ids)>11981000000000007
 return dict(min=min(ids),max=max(ids),reserved=len(ids))
def runV(m):
 history_stats={r:history(r) for r in REPS}
 train=dict(roots=validate_roots(m),replicas=history_stats)
 d=read('design.json');h=d['hold']
 assert [len(h[k]) for k in ['transferT','value_test','cover_test']]==[768,256,1536]
 for group in ['table','baseline']:
  for key in '012':
   a=np.mean([read(k+'/coverage.json')[group][key] for k in REPS],0)
   assert np.array_equal(a,read('coverage.json')[group][key])
 train['ensemble_post']=audit_post(m)
 stamp=chain('V')
 ans={};vec=[]
 for rep in (*REPS,'.'):
  print('V heldout:',rep,flush=True)
  with at(rep):
   x=metrics521.verify(h,'V')
   ans['E3' if rep=='.' else rep]=x
   vec.append(variance521.vectors(x))
 v=variance521.variance(vec)
 out=dict(hashes=stamp,training=train,panels=ans,variance=v)
 save('V.audit',out)
 return out
def finish(report,m):
 if '--cached' not in sys.argv or not Path('V.checked').exists():
  v=runV(m)
 else:
  chain('V');check('V.checked');v=read('V.audit')
 report['V']=dict(audit=sha('V.audit'),hashes=v['hashes'],variance=v['variance'],roots=v['training']['roots'])
 if not Path('T.finish').exists():print('VERIFIED ADVANCE_T');return
 for tag in 'TABC':
  if not Path(tag+'.finish').exists():print('VERIFIED ADVANCE_'+tag);return
  hashes=chain(tag)
  if tag=='T':
   z=metrics521.verify(m,tag)
  elif tag=='A':
   from checkA521 import verify
   z=verify(m)
  elif tag=='B':
   from verifyB import verify
   z=verify(m)
  else:
   from verifyC import verify
   z=verify(m)
  z['hashes']=hashes
  report[tag]=z
  ok=all(z['gates'].values())
  save('gate'+tag+'.json',dict(passed=ok,report=z))
  if not ok:
   report['decision']='STOP_'+tag
   save('RESULTS.json',report)
   print('VERIFIED',report['decision'],sha('RESULTS.json'));return
 print('VERIFIED READY_POWER')
