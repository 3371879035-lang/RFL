"""Training ledger smoke check, before locking. No development roots and no future grades."""
from panels490 import *
import audit490 as au
if __name__=='__main__':
 x=read('direct.json')
 au.G=arrays(x);au.G.update(adjust=np.array(read('post.json')['folds']))
 au.recalibrate({k:list(roots(k)) for k in ('pilot','onpolicy','inq')})
 for x in read('onpolicy.json')[:2]:
  for u in x['rows']:
   v=dict(u,value=predict_net(gate(),u['x']))
   au.check_value(v)
 au.check_actions(list(roots('values')))
 au.read_pairs(read('fork.json'))
 print("paired OOF and fold means checked",flush=True)
 if not (D/'linear.json').exists():sys.exit()
 for r in list(roots('pilot'))[:2]:
  z=all_stream(r);w=json.loads(N.ar.js(z))
  g=grade_stream(w)
  au.online([w],[g]);au.retrace_stats([w],[g])
  au.cf_report([list(enumerate(w['arms'][0]))],[g['cf']+g['skip_cf']])
  x=json.loads(N.ar.js(memory(r)));tg=json.loads(N.ar.js(grade_memory(x)))
  book=[];au.ledger(x['source'],3072,book=book)
  au.factorial_audit.factorial([x],[tg],{r:book},au.ledger,au.mean_ci,au.cf_report)
  au.online([x],[dict(cf=tg['soft_cf'])],True)
  z0=prepare(r);a=arms(z0,z0['ans'])
  for v in a.values():au.verify_trial(json.loads(N.ar.js(v)))
  for i,arm in enumerate(w['arms']):
   if i==3:continue
   book=[]
   for b in arm:au.ledger(b,1536,i==2,book=book)
 oldread=au.read
 au.read=lambda f: {'cal':list(roots('cal'))} if f=='manifest' else oldread(f)
 au.checkcal()
 print("training replay and ledger verified")
