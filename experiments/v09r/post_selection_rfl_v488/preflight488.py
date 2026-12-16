"""Training ledger smoke check, before locking. No development roots and no future grades."""
from panels488 import *
import audit488 as au
if __name__=='__main__':
 x=read('direct.json')
 au.G=arrays(x);au.G.update(adjust=np.array(read('post.json')['folds']))
 au.recalibrate({k:list(roots(k)) for k in ('pilot','onpolicy')})
 for x in read('onpolicy.json')[:2]:
  for u in x['rows']:
   v=dict(u,value=predict_net(gate(),u['x']))
   au.check_value(v)
 print("paired OOF and fold means checked",flush=True)
 if not (D/'linear.json').exists():sys.exit()
 for r in list(roots('pilot'))[:2]:
  z=all_stream(r);w=json.loads(N.ar.js(z))
  g=grade_stream(w)
  au.online([w],[g])
  for i,arm in enumerate(w['arms']):
   if i==3:continue
   book=[]
   for b in arm:au.ledger(b,1536,i==2,book=book)
 print("training replay and ledger verified")
