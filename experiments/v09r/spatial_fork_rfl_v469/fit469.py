from brain469 import *
from concurrent.futures import ProcessPoolExecutor
def collect(r):
 c=context(r);b=base(c);v=roll(c,0,b);cost=v['n'];g=random.Random(seed(r,'fit'));rows=[];m=mem0()
 u=[(l,*EMPTY) for l in range(4)];vs={q:roll(c,1,q) for q in u};cost+=sum(z['n'] for z in vs.values());tar=[q for q in u if repair(vs[b],vs[q])]
 p=g.choice(tar if tar and g.random()<.8 else [q for q in u if q!=b]);ans=(vs[b],vs[p])
 def row(ref,fb,q,o,z,k):
  return (feat(v,fb,m,ref,q,b),np.r_[z['y'],np.subtract(z['y'],o['y']),float(k==1),float(k==2),z['n']/256].astype('f'))
 for q in u:rows.append(row(b,None,q,vs[b],vs[q],0))
 update(m,b,p,*ans);qs=[(p[0],*x) for x in routes(v)]
 for t in (2,3):
  cache={};z=roll(c,t,p);cache[p]=z;o=roll(c,t,b);cache[b]=o;cost+=z['n']+o['n']
  for q in qs:
   existing=set(cache);data=quad(c,t,p,q,cache);cost+=sum(cache[k]['n'] for k in set(cache)-existing);cls=kind(data);rows.append(row(p,ans,q,o,cache[q],cls));rows.append(row(p,None,q,o,cache[q],cls))
  for q in (p,b):rows.append(row(p,ans,q,o,cache[q],0))
 return rows,cost
def train(tag,rs,secs=0,prev=None):
 torch.manual_seed(469);nets=[Net()];nets.append(copy.deepcopy(nets[0]));roles=['rfl','ordinary']
 if prev:
  for role,net in zip(roles,nets):net.load_state_dict(load(f'{prev}_{role}.pt').state_dict())
 opts=[torch.optim.AdamW(z.parameters(),lr=.0007) for z in nets]
 def save(t):
  for net,k in zip(nets,roles):
   dest=D/f'{t}_{k}.pt';assert not dest.exists();torch.save(net.state_dict(),dest)
 g=np.random.default_rng(seed(tag));bank=[];cost=n=updates=nx=0;positives=np.zeros(2);mid=None;start=time.monotonic();ns=time.time_ns()
 with ProcessPoolExecutor(max_workers=6) as pool:
  while True:
   use=rs[n:n+(12 if secs else len(rs))]
   for rows,steps in pool.map(collect,use,chunksize=1):
    bank+=rows;nx+=len(rows);cost+=steps;positives+=sum(r[1][6:8] for r in rows)
   n+=len(use);bank=bank[-40000:];x,y=[torch.tensor(np.stack(a)) for a in zip(*bank)]
   for _ in range(64 if secs else 700):
    i=g.integers(len(bank),size=96);a,z=x[i],y[i]
    for role,net,opt in zip(roles,nets,opts):
     o=net(a);loss=F.binary_cross_entropy_with_logits(o[:,:3],z[:,:3])+F.mse_loss(o[:,8].sigmoid(),z[:,8])
     if role=='rfl':loss+=((o[:,3:6].tanh()-z[:,3:6]).square()*(1+2*z[:,3:6].abs())).mean()+F.binary_cross_entropy_with_logits(o[:,6:8],z[:,6:8],pos_weight=torch.tensor([8.,8.]))
     else:loss+=F.binary_cross_entropy_with_logits(o[:,3:6],z[:,:3])+F.binary_cross_entropy_with_logits(o[:,6:8],z[:,:2])
     opt.zero_grad();loss.backward();opt.step()
    updates+=1
   elapsed=time.monotonic()-start
   if secs and mid is None and elapsed>=secs/2:save('mid');mid=elapsed
   if not secs or elapsed>=secs:break
 save(tag);put(tag+'_fit.json',dict(roots=n,first=rs[0],last=rs[n-1],examples=nx,steps_per_arm=cost,updates_per_arm=updates,positive_labels=positives.tolist(),mid=mid,seconds=time.monotonic()-start,start_ns=ns,end_ns=time.time_ns(),params=sum(p.numel() for p in nets[0].parameters())))
if __name__=='__main__':
 train('warm',list(roots('warm'))[:128])

