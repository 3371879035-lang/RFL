"""Independent training diagnostic. No development or formal contexts."""
from loop491 import *
def test(r):
 c=context(r);o=incumbent(c);v=roll(c,0,o,receipt=True)
 out=dict(r=r,initial=v['n'],failed=1-v['y'][2],choice=None)
 if v['y'][2]:return out
 pool=candidates(v,o);qs=[o]+select_diverse(pool,min(len(pool),8),random.Random(r))
 if len(qs)<2:return out
 def ev(q,t):
  a=roll(c,t,q);return [a['n'],a['y'][2]]
 # nomination by five public, real paired outcomes, independent of every later band.
 nom=[[ev(q,t) for q in qs] for t in range(51,56)]
 scores=np.array(nom)[:,:,1].sum(0);i=int(scores.argmax())
 out.update(nomination=nom,options=qs)
 if not i:return out
 a=qs[i];f=encode(v,v,o)
 mu=float(predict('rfl',[f],[desc(v,o,v,(-1,-1)),desc(v,a,v,pool[a])],0)['delta'][1,2])
 tau=head('rfl')['tau'];ss=[];steps=[]
 # A high-recurrence control, five independent encounters with fixed scene, new tapes.
 for j in range(5):
  t=300+j*10
  pair=[ev(q,t) for q in (o,a)]
  solo=[ev(o,t+1),ev(a,t+2)]
  entry=ev(o,t+3);cost=sum(u[0] for u in pair+solo+[entry])
  cells=[0]*4;cells[2*pair[0][1]+pair[1][1]]=1
  ss.append([1+j,mu,[1,solo[0][1],1,solo[1][1]],cells])
  prob=joint_post(ss,tau)
  steps.append(dict(pair=pair,solo=solo,entry=entry,post=prob,cost=cost))
  if prob>=.95:break
 validation=[[ev(o,t),ev(a,t)] for t in range(401,465)]
 return dict(out,choice=i,mu=mu,tau=tau,steps=steps,validation=validation)
def actual(r):
 # Source + five stable new spawns, identical to repeated-memory challenge.
 m=blank();g=read('linear.json')['rfl']
 src=policy(context(r,30),'rfl',m,g,2*H,1)
 m['commit']=src['opts'][src['held']]
 rows=[]
 for j in range(5):
  c=context(r,31+j)
  b=policy(c,'rfl',m,g,visits=5-j)
  check=[]
  if b['commit']:
   for t in range(401,465):
    check.append([roll(c,t,b['opts'][k])['y'][2] for k in [b['old'],b['held']]])
  rows.append([b,check])
 return dict(r=r,source=src,rows=rows)
if __name__=='__main__':
 import sys
 with ProcessPoolExecutor(12) as pool:
  fn=actual if '--live' in sys.argv else test
  z=list(pool.map(fn,roots('ident')))
  put('id_live.json' if fn==actual else 'id_control.json',z)
  print(fn.__name__,len(z))
