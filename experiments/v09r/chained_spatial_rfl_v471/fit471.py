from brain471 import *
from concurrent.futures import ProcessPoolExecutor
def sample(r):
 c=context(r);b=base(c);v=roll(c,0,b);g=random.Random(seed(r,'tr'));u=[(k,*EMPTY) for k in range(4)]
 zs={q:roll(c,1,q,receipt=True) for q in u};cost=v['n']+sum(z['n'] for z in zs.values());loc=[q for q in u if repair(zs[b],zs[q])]
 p=g.choice(loc if loc and g.random()<.8 else [q for q in u if q!=b]);ans=(zs[b],zs[p]);m=mem0();rows=[];pairs=[]
 def target(a,z,k):return np.r_[z['y'],np.subtract(z['y'],a['y']),k==1,k==2,z['n']/256,0<=z['routehit']<a['when'][0]].astype('f')
 for q in u:rows.append((feat(v,None,m,b,q,b),target(zs[b],zs[q],0)))
 update(m,b,p,*ans);# All region sources; paired current exits sampled uniformly across different forks.
 ev=routes(v);g.shuffle(ev)
 qs=[(p[0],*a) for a in ev[:6]+regions(dict(v,end=v['path'][-1]),ans)]
 v['end']=v['path'][-1]
 # Same exits, same independent tapes. Average each complete group BEFORE constructing within-site preferences.
 accum={q:[] for q in [p,b]+qs}
 for t in (200,201):
  cache={q:roll(c,t,q) for q in (b,p)};cost+=sum(z['n'] for z in cache.values())
  for q in qs:
   before=set(cache);d=quad(c,t,p,q,cache);cost+=sum(cache[k]['n'] for k in set(cache)-before)
   accum[q].append(target(cache[b],cache[q],kind(d)))
  for q in (p,b):accum[q].append(target(cache[b],cache[q],0))
 for mode in ('full','summary','sealed'):
  ids={};ma=mem0() if mode=='sealed' else m
  for q,ys in accum.items():
   ids[q]=len(rows);rows.append((feat(v,ans if mode!='sealed' else None,ma,p,q,b,mode),np.mean(ys,0)))
  for q in qs:
   for d in qs:
    if q>=d:continue
    a=rows[ids[q]][1];h=rows[ids[d]][1]
    # Real relative outcomes. Never assign synthetic targets based solely on which receipt was read.
    du=float((a[:3]-h[:3])@[.2,.15,.65]);dr=du+float(sum(a[6:8]-h[6:8]))*2
    if abs(dr)+abs(du)>1e-5:pairs.append((ids[q],ids[d],dr,du))
 return rows,pairs,cost
def train(tag,rs,duration=0,prev=None):
 torch.manual_seed(471);a=Net();nets=[a,copy.deepcopy(a)];roles=('rfl','ordinary');opts=[];cost=updates=n=examples=nrank=0;mid=None;g=np.random.default_rng(seed(tag))
 for role,net in zip(roles,nets):
  if prev:net.load_state_dict(load(prev+'_'+role+'.pt').state_dict())
  opts.append(torch.optim.AdamW(net.parameters(),lr=.0007))
 def save(k):
  for role,net in zip(roles,nets):
   f=D/f'{k}_{role}.pt';assert not f.exists();torch.save(net.state_dict(),f)
 start=time.monotonic();ns=time.time_ns();bank=[]
 with ProcessPoolExecutor(max_workers=6) as ex:
  while True:
   batch=rs[n:n+(8 if duration else len(rs))]
   for rows,pairs,steps in ex.map(sample,batch,chunksize=1):
    bank.append((rows,pairs));cost+=steps;examples+=len(rows);nrank+=len(pairs)
   bank=bank[-320:];n+=len(batch);rows=[];pairs=[]
   for rec,pa in bank:
    off=len(rows);pairs.extend((i+off,j+off,v,w) for i,j,v,w in pa);rows.extend(rec)
   X,Y=[torch.tensor(np.stack(q)) for q in zip(*rows)];pa=np.asarray(pairs)
   for _ in range(56 if duration else 1050):
    ids=g.integers(len(X),size=96);pp=pa[g.integers(len(pa),size=48)];ix=np.r_[ids,pp[:,0].astype(int),pp[:,1].astype(int)];y=Y[ix]
    for j,(net,opt) in enumerate(zip(nets,opts)):
     o=net(X[ix]);loss=F.binary_cross_entropy_with_logits(o[:,:3],y[:,:3])+F.mse_loss(o[:,8].sigmoid(),y[:,8])+F.binary_cross_entropy_with_logits(o[:,9],y[:,9])
     if j==0:
      conditional=y[:,6:8]
      loss+=((o[:,3:6].tanh()-y[:,3:6]).square()*(1+2*y[:,3:6].abs())).mean()+(F.binary_cross_entropy_with_logits(o[:,6:8],conditional.clamp(0,1),pos_weight=torch.tensor([6.,6.]),reduction='none')).mean()
     else:loss+=F.binary_cross_entropy_with_logits(o[:,3:6],y[:,:3])+F.binary_cross_entropy_with_logits(o[:,6:8],y[:,:2])
     score=o[:,:3].sigmoid()@torch.tensor([.2,.15,.65])
     if j==0:score=score+2.8*o[:,6:8].sigmoid().sum(1)+.7*(o[:,3:6].tanh()@torch.tensor([.35,.15,.8]))
     delta=torch.tensor(pp[:,2+j],dtype=torch.float32);diff=score[96:144]-score[144:];loss+=(F.softplus(-delta.sign()*diff*4)*delta.abs()).mean()
     opt.zero_grad();loss.backward();opt.step()
    updates+=1
   dt=time.monotonic()-start
   if duration and mid is None and dt>=duration/2:save('mid');mid=dt
   if not duration or dt>=duration:break
 save(tag);put(tag+'_fit.json',dict(roots=n,first=rs[0],last=rs[n-1],examples=examples,rank_pairs=nrank,steps_per_arm=cost,updates_per_arm=updates,mid=mid,seconds=time.monotonic()-start,start_ns=ns,end_ns=time.time_ns(),params=sum(p.numel() for p in nets[0].parameters())))
if __name__=='__main__':train('warm',list(roots('warm'))[:192])

