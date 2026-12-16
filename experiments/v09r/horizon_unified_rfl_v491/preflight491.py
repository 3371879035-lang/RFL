"""Training ledger smoke check, before locking. No development roots and no future grades."""
from panels491 import *
import audit491 as au
if __name__=='__main__':
 x=read('direct.json')
 au.G=arrays(x);au.G.update(adjust=np.array(read('post.json')['folds']))
 au.recalibrate({k:list(roots(k)) for k in ('pilot','onpolicy','inq')})
 for x in read('onpolicy.json')[:2]:
  for u in x['rows']:
   v=dict(u,value=predict_net(gate(),u['x']))
   au.check_value(v)
 au.check_actions(list(roots('values')))
 au.ha.check({k:list(roots(k)) for k in ('horizon','delayed')})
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
 # Cover multiple options and the delayed-remainder diagnostic on training IDs only.
 for r in list(roots('pilot'))[:24]:
  w=json.loads(N.ar.js(dict(r=r,arms=[flow(r,'rfl',read('linear.json')['rfl'])])))
  if not any((l.get('diagnostic') or {}).get('back') and l['left']>=512 for b in w['arms'][0] for l in b['log']):continue
  g=json.loads(N.ar.js(grade_stream(w)))
  v=au.retrace_stats([w],[g])
  if v['horizon']:
   print("post-seal diagnostic preflight on pilot",r,v['counts']['proposed'],flush=True);break
 oldread=au.read
 au.read=lambda f: {'cal':list(roots('cal'))} if f=='manifest' else oldread(f)
 au.checkcal()
 print("training replay and ledger verified")
