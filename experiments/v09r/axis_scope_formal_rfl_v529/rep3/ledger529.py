"""Audit only recorded arrays, exposure, sealed actions and grades. No policy or environment imports."""
import os,contextlib
from audit529 import *
from verifyA import traincheck
from verifyCV import verify_cv
from verifyScope import verify as scopecheck
from verifyCross import check_summary
from verifyPost import audit_post
from verifyT import mixcheck
import metrics529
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
   if k==2:assert all(q['local_steps']==1250*read('choice.json')['pair'] and q['scope_steps']==1250 and q['scope_weight']==.10 for q in rr)
  a=traincheck(cfg);a.update(isolation=verify_cv(),post=audit_post(cfg),mix=mixcheck(cfg),summary=check_summary(cfg),scope=scopecheck(cfg))
  coverage()
  return a
def validate_roots(m):
 d=read('design.json')
 assert [d[k]['seed'] for k in REPS]==[501,502,503]
 ids=sum(m.values(),[])+sum(read('space_roots.json').values(),[])+read('extra.json')
 for k in REPS:
  ids+=sum(d[k]['roots'].values(),[])+d[k]['extra']
  assert len(d[k]['roots']['fit'])==1024
 assert len(ids)==len(set(ids)) and min(ids)>14781000000000007
 return dict(min=min(ids),max=max(ids),reserved=len(ids))
def classify(z,tag):
 z['v521_legacy']=dict(z['gates'])
 if tag=='T':
  z['gates'].update(choice=all(z['transfer'][k]['wins'][0]>z['transfer'][k]['wins'][1] for k in ('Pre','StrongFull')),
    external=z['coverage']['end2end']['pair']['d']['net']>0,strict_roots=z['coverage']['local']['roots'][-1]>=3)
  del z['gates']['beats_summary']
 if tag=='C':
  dropped={'mechanism':['choice_Mismatch','choice_Summary'],'chain':['beats_summary'],'memory':['win'],'stream':['reset']}
  for k,remove in dropped.items():
   a=z[k];a['v521_legacy']=dict(a['gates'])
   for j in remove:del a['gates'][j]
   if k=='chain':
    a['gates'].update(external=a['end2end']['pair']['d']['net']>0,strict_roots=a['local']['roots'][-1]>=3)
   z['gates'][k]=all(a['gates'].values())
  assert [len(z[k]['gates']) for k in ('mechanism','memory','chain','stream')]==[6,3,3,7]
def finish(report,m):
 check('training.done')
 if not Path('training.audit').exists() or '--cached' not in sys.argv:
  save('training.audit',dict(roots=validate_roots(m),replicas={r:history(r) for r in REPS},post=audit_post(m)))
 else:check('training.checked')
 from checkChoice import validate
 report['selection']=validate(m)
 report['training']=sha('training.audit')
 for tag in 'TABC':
  if not Path(tag+'.finish').exists():print('VERIFIED ADVANCE_'+tag);return
  hashes=chain(tag)
  if tag=='T':
   z=metrics529.verify(m,tag)
  elif tag=='A':
   from checkA529 import verify
   z=verify(m)
  elif tag=='B':
   from verifyB import verify
   z=verify(m)
  else:
   from verifyC import verify
   z=verify(m)
  classify(z,tag)
  z['hashes']=hashes
  report[tag]=z
  ok=all(z['gates'].values())
  save('gate'+tag+'.json',dict(passed=ok,report=z))
  if not ok:
   report['decision']='STOP_'+tag
   save('RESULTS.json',report)
   print('VERIFIED',report['decision'],sha('RESULTS.json'));return
 from power529 import settle
 settle(report)
