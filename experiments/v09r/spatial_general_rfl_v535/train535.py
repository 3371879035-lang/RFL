from space535 import *
import time,json,os
from concurrent.futures import ProcessPoolExecutor as Pool
ARMS='rsd'
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,x):
 with Path(p).open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def rd(p):return json.loads(Path(p).read_bytes())
def stamp(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
def shifts(r,n,i):
 g=np.random.default_rng(r);rate=(.225,.40)[i//2%2]
 return [0]+np.cumsum(g.random(n-1)<rate).tolist()
def weights(path):
 with np.load(path) as f:return {k:f[k] for k in f.files}
def data(example,w,arm,c,t,rng):
 h,Q,b=example
 x,l=inputs(h,Q,arm,b)
 # all rollouts below are training-only. Y never enters proposal/revision.
 final=[]
 for q in Q:
  v=play(c,t,q);g=(h+[packet(q,v,b)])[-L:]
  choices,_=proposals(g)
  final.append(choose(w,arm,g,choices,b,True) if w else choices[rng.integers(len(choices))])
 def score(q):return np.array([W.roll(c,t+10+j,q)['y'] for j in range(4)])
 y=np.stack([score(q) for q in Q]);a=y[:,:,2];z=np.stack([score(q) for q in final])[:,:,2]
 target=np.stack([a,a*(1-a[0]),(1-a)*a[0],z,y[:,:,0],y[:,:,1],y[:,:,0]*(1-y[0,:,0]),(1-y[:,:,0])*y[0,:,0]],-1).mean(1)
 return x,l,target,final
cache={}
def sample(arg):
 folder,rep,k,i,arm,base=arg
 r=root(base,10+rep,i,True)
 if k:
  key=(folder,rep,k,arm)
  if key not in cache:cache[key]=[weights(Path(folder)/f'{rep}{arm}{k-1}.npz')]
  w=cache[key]
 else:w=None
 rng=np.random.default_rng(r+77);M=[];reports=[];records=[]
 for b,s in enumerate(shifts(r,4,i)):
  c=W.context(r,0,s);start=W.incumbent(c)
  M,end,log,e=block(c,10000*b,start,M,b,arm,w,rng)
  reports.append([s,end,[[*u[:3]] for u in log]])
  if b in (0,2):
   h,Q,_=e
   # half first receipt, half second, before scoring any targets
   if i%2==b//2:
    h=h[:-1];Q,_=proposals(h)
   x,l,y,final=data((h,Q,b),w,arm,c,10000*b+4000,rng)
   records.append((x,l,y))
   reports[-1].extend([Q,final])
 return r,arm,records,reports
def batchfile(p,rows):
 n=len(rows);x=np.zeros((n,K,X),'f');l=np.zeros((n,K,L,F),'f');mask=np.zeros((n,K,L),bool);y=np.zeros((n,K,8),'f')
 for i,(a,b,c) in enumerate(rows):
  m=len(a);x[i,:m]=a;l[i,:m,:b.shape[1]]=b;y[i,:m]=c;mask[i,:m,:b.shape[1]]=1
 np.savez_compressed(p,x=x,h=l,y=y,mask=mask)
def fit(job):
 import torch as T
 from torch import nn
 T.set_num_threads(1)
 out,rep,k,arm,base=job
 seed=(base//10**12)*100+rep
 T.manual_seed(seed)
 class Model(nn.Module):
  def __init__(self):
   super().__init__();self.q=nn.Linear(X,64);self.t=nn.Linear(F,64);self.z=nn.Linear(192,128);self.o=nn.Linear(128,8)
  def forward(self,x,h,m):
   a=self.q(x).tanh();b=self.t(h).tanh()
   l=((a.unsqueeze(-2)*b).sum(-1)/8).masked_fill(~m,-1e5)
   v=(l.softmax(-1).unsqueeze(-1)*b).sum(-2)
   return self.o(self.z(T.cat((a,v,a*v),-1)).tanh())
 model=Model()
 if k:model.load_state_dict({name:T.from_numpy(v) for name,v in weights(out/f'{rep}{arm}{k-1}.npz').items()})
 opt=T.optim.AdamW(model.parameters(),lr=[.002,.001,.0005][k],weight_decay=.01)
 files=[np.load(out/f'{rep}{arm}{j}.data.npz') for j in range(k+1)]
 x,h,y,m=[T.from_numpy(np.concatenate([f[u] for f in files])) for u in ('x','h','y','mask')]
 if arm=='d':assert not h[...,S:].any()
 steps=(450,850,1510)[k];losses=[]
 gen=T.Generator().manual_seed(seed*10+k)
 for j in range(steps):
  ix=T.randint(len(x),(32,),generator=gen)
  label=y[ix];mask=m[ix];a=mask[:,:,0].float();n=a.sum(1,True)
  z=model(x[ix],h[ix],mask);p=z.sigmoid()
  loss=(nn.functional.binary_cross_entropy_with_logits(z,label,reduction='none')*T.tensor([2.,1.,1.,1.,.3,.3,.3,.3])).sum(-1)
  # full outcomes and paired rescue/break in every arm. r,d add menu-relative objectives.
  e=p[:,:,:4]-label[:,:,:4]
  rel=e-(e*a[:,:,None]).sum(1,True)/n[:,:,None]
  obj=((loss+(3 if arm!='s' else 0)*rel.square().sum(-1))*a/n).sum(1).mean()
  opt.zero_grad();obj.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  losses.append(float(obj.detach()))
 w={a:b.detach().numpy() for a,b in model.state_dict().items()}
 file=out/f'{rep}{arm}{k}.npz';np.savez(file,**w)
 with T.no_grad():
  a=int(m[0,:,0].sum());b=int(m[0,0].sum())
  diff=np.abs(model(x[:1],h[:1],m[:1]).sigmoid()[0,:a].numpy()-net(w,x[0,:a].numpy(),h[0,:a,:b].numpy())).max()
  assert diff<2e-5
 return dict(rep=rep,k=k,arm=arm,seed=seed,steps=steps,params=sum(v.size for v in w.values()),menus=len(x),loss=[np.mean(losses[:50]),np.mean(losses[-50:])],infer_err=float(diff),sha=digest(file))
def train(out,base):
 out.mkdir()
 journal=[];starts=[0,256,640,1024]
 with Pool(11) as pool,Pool(3) as learners:
  for k in range(3):
   for rep in range(3):
    pack={a:[] for a in ARMS}
    jobs=[(str(out),rep,k,i,a,base) for i in range(starts[k],starts[k+1]) for a in ARMS]
    with (out/f'practice{rep}{k}.jsonl').open('x') as log:
     for r,a,rec,b in pool.map(sample,jobs,chunksize=3):
      pack[a].extend(rec)
      log.write(json.dumps([r,a,b],separators=(',',':'))+'\n')
    for a in ARMS:batchfile(out/f'{rep}{a}{k}.data.npz',pack[a])
    stamp('practice',rep,k,len(jobs))
    jobs=[(out,rep,k,a,base) for a in ARMS]
    records=list(learners.map(fit,jobs))
    put(out/f'fit{rep}{k}.json',records)
    journal+=records;stamp('trained',rep,k,[round(v['loss'][1],4) for v in records])
 put(out/'terminal.json',journal)
 stamp('frozen',digest(out/'terminal.json'))
