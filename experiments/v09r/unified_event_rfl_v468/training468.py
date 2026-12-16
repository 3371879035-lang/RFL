from agent468 import *
from concurrent.futures import ProcessPoolExecutor
import random
def sample(arg):
 env,r=arg;c=scen(env,r,0,0);z=roll(c,0);g=random.Random(seed(r,'bank'));cache={};cost=z['n']
 def get(t,p):
  nonlocal cost
  if (t,p) not in cache:
   x=roll(c,t,p);cache[t,p]=x;cost+=x['n']
  return cache[t,p]
 def row(q,p,ans,mem,t,ch):
  o,b=get(t,()),get(t,q);y=np.array(b['y'],'f');d=y-o['y'];return (inp(env,z,p,ans,mem,q),np.r_[y,d,ch,b['n']/(14 if env else 256),0].astype('f'))
 opts=candidates(z,());m=mem0();base=get(1,());rows=[row(q,(),None,m,1,0) for q in opts];qq=[q for q in opts if q]
 if not qq:return rows,cost
 targets=[q for q in qq if repair(base,get(1,q))]
 p=g.choice(targets if targets and g.random()<.8 else qq);ans=(base,get(1,p));update(m,p,ans)
 opts=candidates(z,p);g.shuffle(opts);selected=opts[:10]+[q for q in opts[10:] if len(q)==2 and q[-1][0]==2]
 for q in selected:
  ch=0
  if len(q)==2:
   # Distinct future tape. Use independently verified four-arm label including spatial bypass.
   v=quad(c,2,p,q);cost+=sum(x['n'] for x in v);ch=int(chain_kind(env,p,q,v)!='none')
  rows.append(row(q,p,ans,m,2,ch))
  if g.random()<.35:rows.append(row(q,p,None,mem0(),2,ch))
 return rows,cost
def loadnet(name):
 net=Net();net.load_state_dict(torch.load(D/name,weights_only=True));return net.eval()
def train(env,tag,rootlist,duration=0,previous=None):
 torch.manual_seed(468+env);nets=[Net()];nets.append(copy.deepcopy(nets[0]));roles=['rfl','ordinary'];g=np.random.default_rng(seed(env,tag));opts=[]
 for role,net in zip(roles,nets):
  if previous:net.load_state_dict(loadnet(f'{previous}_{env}_{role}.pt').state_dict())
  opts.append(torch.optim.AdamW(net.parameters(),lr=.0008))
 def save(pref):
  for role,net in zip(roles,nets):
   n=D/f'{pref}_{env}_{role}.pt';assert not n.exists();torch.save(net.state_dict(),n)
 start=time.monotonic();n=steps=it=positives=examples=0;bankrows=[];mid=None
 with ProcessPoolExecutor(max_workers=6) as ex:
  while True:
   rs=rootlist[n:n+(12 if duration else len(rootlist))]
   for rows,cost in ex.map(sample,[(env,r) for r in rs],chunksize=1):
    bankrows.extend(rows);steps+=cost;examples+=len(rows);positives+=sum(int(v[1][6]) for v in rows)
   n+=len(rs);bankrows=bankrows[-40000:];x,y=(torch.tensor(np.stack(col)) for col in zip(*bankrows))
   for _ in range(48 if duration else 600):
    ix=g.integers(len(x),size=96);a,b=x[ix],y[ix]
    for j,(net,opt) in enumerate(zip(nets,opts)):
     o=net(a);loss=F.binary_cross_entropy_with_logits(o[:,:3],b[:,:3])+F.mse_loss(o[:,7].sigmoid(),b[:,7]);loss+=((o[:,3:6].tanh()-b[:,3:6]).square()*(1+2*b[:,3:6].abs())).mean()+F.binary_cross_entropy_with_logits(o[:,6],b[:,6],pos_weight=torch.tensor(8.)) if not j else F.binary_cross_entropy_with_logits(o[:,3:6],b[:,:3])+F.binary_cross_entropy_with_logits(o[:,6],b[:,2])
     opt.zero_grad();loss.backward();opt.step()
    it+=1
   elapsed=time.monotonic()-start
   if duration and mid is None and elapsed>=duration/2:save('mid');mid=elapsed
   if not duration or elapsed>=duration:break
 save(tag);write(f'{tag}_{env}.json',dict(roots=n,examples=examples,positive_program_examples=positives,physical_steps_per_arm=steps,updates_per_arm=it,seconds=time.monotonic()-start,mid=mid,params=sum(p.numel() for p in nets[0].parameters())))
if __name__=='__main__':
 for env in (0,1):train(env,'warm',list(roots('warm',env))[:96])

