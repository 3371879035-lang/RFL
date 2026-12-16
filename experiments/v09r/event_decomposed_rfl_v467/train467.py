from native467 import *
from brain467 import *
from concurrent.futures import ProcessPoolExecutor
import time,copy
K=25
def diverse(opts,g,k):
 groups={}
 for p,(op,t) in opts:
  if t<0 or not p:continue
  c=p[-1] if op==2 else next((x for x in p if x not in ()),p[0])
  groups.setdefault((min(t//5,2),c[3],c[0]),[]).append((p,(op,t)))
 for a in groups.values():g.shuffle(a)
 keys=list(groups);g.shuffle(keys);out=[]
 while len(out)<k and keys:
  for key in keys[:]:
   out.append(groups[key].pop())
   if not groups[key]:keys.remove(key)
   if len(out)>=k:break
 return out
def collect(r):
 cost=0;g=rng(r,'train');law=n.schedule(r,'s')[0];target=r%3
 def roll(s,p=()):
  nonlocal cost
  v=run(s,r,p);cost+=len(v['state']);return v
 # Open failure stratum only from a completed ordinary trajectory, never a mechanism id.
 stream=n.schedule(r,'s',64,.225)
 for i in range(64):
  law=stream[i]
  s=spec(r,i//8,i,law);v=roll(s)
  if v['bit']==target:break
 e=i//8;g0=spec(r,e,600,law);old=roll(g0);prior=tuple(g.choice(list(atoms(v))) for _ in range(1));m={'pair':(old,roll(g0,prior)),'p':prior} if r%2 else {}
 parent=();ans=None;rows=[];seen=[]
 for turn in (0,1):
  tab=dict(options(v,parent));keep=[((),tab[()])]+([(parent,tab[parent])] if parent else [])
  opts=keep+diverse([(p,k) for p,k in tab.items() if p not in [q for q,_ in keep]],g,K-len(keep))
  assert len(opts)==K
  trial=s if turn==0 and g.random()<.60 else spec(r,e,700+turn,law)
  base=roll(trial);ys=[roll(trial,p) for p,_ in opts];y=np.stack([bits(a) for a in ys]);delta=y-bits(base)
  rows.append((*inputs(v,ans,m,opts),y,delta));seen.append([len(set((min(ptr//5,2),pg[-1][3]) for pg,(op,ptr) in opts if pg and ptr>=0)),int((delta!=0).any())])
  ids=[k for k,a in enumerate(ys) if repaired(base,a)]
  j=g.choice(ids) if ids and g.random()<.7 else g.randrange(1,K);parent=opts[j][0];ans=(base,ys[j])
 return rows,cost,v['bit'],seen
def loadnet(file):
 z=Net();z.load_state_dict(torch.load(D/file,weights_only=True));return z.eval()
def train(tag,rs,seconds=0,rounds=1600,prev=None):
 torch.manual_seed(467);a=Net();b=copy.deepcopy(a);nets=(a,b);roles=('rfl','ordinary')
 if prev:
  for net,role in zip(nets,roles):net.load_state_dict(loadnet(prev+'_'+role+'.pt').state_dict())
 opts=[torch.optim.AdamW(z.parameters(),lr=.0008 if not seconds else .00045) for z in nets]
 def save(name):
  for net,k in zip(nets,roles):
   path=D/(name+'_'+k+'.pt');assert not path.exists();torch.save(net.state_dict(),path)
 start=time.monotonic();begin=time.time_ns();steps=updates=nr=0;bank=[];g=rng(tag,1);mid=None;classes=[0]*4;coverage=0;anydelta=0;rs=list(rs)
 with ProcessPoolExecutor(max_workers=5) as pool:
  while True:
   use=rs[nr:nr+(24 if seconds else len(rs))];assert use
   for rows,c,v,seen in pool.map(collect,use,chunksize=4):
    bank.extend(rows);steps+=c;classes[v]+=1;coverage+=sum(s[0] for s in seen);anydelta+=sum(s[1] for s in seen)
   nr+=len(use);bank=bank[-4096:]
   for _ in range(48 if seconds else rounds):
    rows=g.choices(bank,k=24)
    for net,o,role in zip(nets,opts,roles):trainbatch(net,o,rows,role)
    updates+=1
   elapsed=time.monotonic()-start
   if seconds and not mid and elapsed>=seconds/2:
    save('mid');mid=dict(seconds=elapsed,roots=nr,steps=steps,updates=updates,ns=time.time_ns())
   if not seconds or elapsed>=seconds:break
 save(tag);put(tag+'_training.json',dict(start_ns=begin,end_ns=time.time_ns(),roots=nr,steps_per_arm=steps,updates_per_arm=updates,seconds=time.monotonic()-start,mid=mid,params=sum(p.numel() for p in a.parameters()),classes=classes,contrast_groups=2*nr,groups_with_nonzero_delta=anydelta,mean_time_action_cells=coverage/(2*nr),first=rs[0],last=rs[nr-1]))
if __name__=='__main__':
 import sys
 k=int(sys.argv[1]);size=384;train('short'+str(k),list(roots('short'))[k*size:(k+1)*size],prev=('short'+str(k-1) if k else None))

