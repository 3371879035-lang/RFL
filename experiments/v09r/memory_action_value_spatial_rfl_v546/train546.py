from space546 import *
import time,json,os
from concurrent.futures import ProcessPoolExecutor as Pool
ARMS='rsdx'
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
def dense(v):
 a=v['spatial']
 return [len(a)/256, min(11,int(a[:,22].min()))/11,
         1-(a[:,:2]==a[:,2:4]).all(1).mean(),(a[:,13:21]>=3).mean()]
def data(example,w,arm,c,t,rng):
 h,Q,b=example
 x,l=inputs(h,Q,arm,b)
 # all rollouts below are training-only. Y never enters proposal/revision.
 final=[]
 for q in Q:
  v=play(c,t,q);g=(h+[packet(q,v,b)])[-L:]
  choices,_=proposals(g)
  final.append(choose(w,arm,g,choices,b,True) if w else choices[rng.integers(len(choices))])
 # Split by tape, not by candidate; no labels in the nomination or continuation.
 # 248 simulations = 25 per item (probe, direct and revision) plus adaptive discovery.
 m=len(Q)
 probe=[[W.roll(c,t+40+j,q,detail=True) for j in range(3)] for q in Q]
 discovery=np.array([[v['y'][2] for v in row] for row in probe],dtype=np.uint8)
 path=np.array([[dense(v) for v in row] for row in probe])
 dist=np.abs(path[:,None]-path[None,:]).mean((2,3))
 gap=np.abs(discovery.mean(1)[:,None]-discovery.mean(1)[None,:])
 priority=(dist+.01)/(1+3*gap)
 ij=list(zip(*np.triu_indices(m,1))) or [(0,0)]
 rivals=sorted(ij,key=lambda z:-priority[z])[:3]
 records=np.full((110,4),-1,dtype=np.int16)
 dif=discovery.sum(1,dtype=int);hits=dif[:,None]-dif[None,:]
 size=np.full((m,m),3)
 for u in range((248-28*m)//2):
  i,j=rivals[u%len(rivals)]
  a0,b0=[W.roll(c,t+50+u,Q[k])['y'][2] for k in (i,j)]
  records[u]=[i,j,a0,b0]
  hits[i,j]+=a0-b0;hits[j,i]+=b0-a0;size[i,j]+=1;size[j,i]+=1
 # Continuous salience, not a minimum number of flips. Keep an unweighted all-pair term.
 salience=(np.abs(hits)/size+dist+1/np.sqrt(size)*dist)*np.sqrt(size)
 memo={}
 def score(q):
  if q not in memo:memo[q]=[W.roll(c,t+10+j,q,detail=True) for j in range(12)]
  return memo[q]
 y=np.array([[v['y'] for v in score(q)] for q in Q]);a=y[:,:,2]
 z=np.array([[W.roll(c,t+10+j,q)['y'][2] for j in range(12)] for q in final])
 D=np.array([[v['actions']!=u['actions'] for v,u in zip(score(q),score(Q[0]))] for q in Q])
 assert not ((a!=a[0]) & ~D).any()
 C=a!=a[0]
 U=a*C
 def ratio(x,n):return x.sum(1)/np.maximum(1,n.sum(1))
 process=np.array([[dense(v) for v in score(q)] for q in Q]).mean(1)
 target=np.stack([a.mean(1),ratio(C,D),ratio(U,C),z.mean(1),y[:,:,0].mean(1),y[:,:,1].mean(1),
    (y[:,:,0]*(1-y[0,:,0])).mean(1),((1-y[:,:,0])*y[0,:,0]).mean(1),D.mean(1)],-1)
 counts=np.stack([D,C,U],-1).reshape(len(Q),3,4,3).sum(2)
 target=np.concatenate([target,.5+.5*(process-process[0]),counts.reshape(len(Q),9),
   np.stack([(a*(1-a[0])).mean(1),((1-a)*a[0]).mean(1)],-1)],1)
 assert np.array_equal((target[:,22:24]*12).round(),np.stack([U.sum(1),C.sum(1)-U.sum(1)],1))
 pre=inputs(h[:-1],Q,arm,b) if len(h)>1 else None
 paths=np.array([[hashlib.blake2b(bytes(v['actions']),digest_size=16).digest() for v in score(q)] for q in Q],dtype='V16')
 links=(paths[:,None,:]!=paths[None,:,:]).sum(-1)
 assert np.all(links[:,0]==D.sum(1))
 return x,l,target,final,pre,(links,discovery,a,records,salience,process,dist)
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
  c=W.context(r,0,s);start=end if b and carry() else W.incumbent(c)
  if b==2:
   prev=W.context(r,0,reports[1][0])
   checks=[play(prev,15000+u,start) for u in range(4)]
   # Screening attempts never enter history.
  M,end,log,e=block(c,10000*b,start,M,b,arm,w,rng)
  reports.append([s,end,[[*u[:3]] for u in log]])
  if b in (0,2):
   h,Q,_=e
   cls=0
   if b==2 or i%2==0:
    h=h[:-1];Q,_=proposals(h)
   elif (i//2)%2==0:
    # retain the previous public challenger menu across the newly experienced practice.
    frozen,_=proposals(h[:-1])
    Q=([h[-1][0]]+[a for a in frozen if a!=h[-1][0]])[:K]
   if b==2:
    assert start==h[-1][0]==Q[0]
    # Other tapes; screen never sent to learner, not used for nomination or targets.
    screen=[]
    # No extra candidate-dependent screening calls in the main streams.
   x,l,y,final,pre,links=data((h,Q,b),w,arm,c,10000*b+4000,rng)
   records.append((x,l,y,pre,cls,links))
   reports[-1].extend([Q,final])
   if b==2:reports[-1].append(dict(checks=[[v['n'],v['y']] for v in checks],screen=screen,cls=cls))
 return r,arm,records,reports
def batchfile(p,rows):
 n=len(rows);x=np.zeros((n,K,X),'f');l=np.zeros((n,K,L,F),'f');mask=np.zeros((n,K,L),bool);y=np.zeros((n,K,24),'f')
 px=x.copy();pl=l.copy();pm=mask.copy()
 discovery=np.zeros((n,K,3),np.uint8);confirmation=np.zeros((n,K,12),np.uint8)
 extensions=np.empty((n,110,4),np.int16);salience=np.zeros((n,K,K),'f');distance=salience.copy()
 absolute=np.zeros((n,K,4),'f')
 links=np.zeros((n,K,K),np.uint8)
 for i,(a,b,c,pre,cl,diff) in enumerate(rows):
  diff,disc,confirm,extensions[i],sal,proc,dist=diff
  salience[i,:len(a),:len(a)]=sal;distance[i,:len(a),:len(a)]=dist;absolute[i,:len(a)]=proc
  discovery[i,:len(a)]=disc;confirmation[i,:len(a)]=confirm
  links[i,:len(a),:len(a)]=diff
  if pre is not None:
   u,v=pre;px[i,:len(u)]=u;pl[i,:len(u),:v.shape[1]]=v;pm[i,:len(u),:v.shape[1]]=1
  m=len(a);x[i,:m]=a;l[i,:m,:b.shape[1]]=b;y[i,:m]=c;mask[i,:m,:b.shape[1]]=1
 np.savez_compressed(p,x=x,h=l,y=y,mask=mask,px=px,ph=pl,pm=pm,links=links,discovery=discovery,confirmation=confirmation,extensions=extensions,salience=salience,distance=distance,absolute=absolute,cls=np.array([row[4] for row in rows]))
def check_columns(f):
 with np.load(f) as z:
  a=z['confirmation'].astype(int);y=z['y'];valid=z['mask'][:,:,0]
  assert a.shape[-1]==12 and ((a==0)|(a==1)).all() and np.allclose(a.mean(2),y[:,:,0])
  up=(a*(1-a[:,:1])).sum(2);dn=((1-a)*a[:,:1]).sum(2)*valid
  assert np.allclose(up,y[:,:,22]*12) and np.allclose(dn,y[:,:,23]*12)
  assert np.allclose((up-dn)[valid],((y[:,:,0]-y[:,:1,0])*12)[valid])
  d,c,u=y[:,:,13:22].reshape(*valid.shape,3,3).sum(2).transpose(2,0,1)
  assert (up==u).all() and (dn==c-u).all() and (c<=d).all() and not y[~valid].any()
def fit(job):
 import torch as T
 from torch import nn
 T.set_num_threads(1)
 out,rep,k,arm,base,*design=job
 flags=design[0] if design else rd('recipe.json')['bits']
 low,shrink,rank,relative=map(int,flags)
 for kk in range(k+1):check_columns(out/f'{rep}{arm}{kk}.data.npz')
 seed=(base//10**12)*100+rep
 T.manual_seed(seed)
 class Model(nn.Module):
  def __init__(self):
   super().__init__();self.q=nn.Linear(X,64);self.t=nn.Linear(F,64);self.z=nn.Linear(192,128);self.o=nn.Linear(128,15)
  def forward(self,x,h,m):
   a=self.q(x).tanh();b=self.t(h).tanh()
   l=((a.unsqueeze(-2)*b).sum(-1)/8).masked_fill(~m,-1e5)
   v=(l.softmax(-1).unsqueeze(-1)*b).sum(-2)
   return self.o(self.z(T.cat((a,v,a*v),-1)).tanh())
 model=Model()
 if k:model.load_state_dict({name:T.from_numpy(v) for name,v in weights(out/f'{rep}{arm}{k-1}.npz').items()})
 opt=T.optim.AdamW(model.parameters(),lr=[.002,.001,.0005][k],weight_decay=.01)
 files=[np.load(out/f'{rep}{arm}{j}.data.npz') for j in range(k+1)]
 x,h,y,m,px,ph,pm=[T.from_numpy(np.concatenate([f[u] for f in files])) for u in ('x','h','y','mask','px','ph','pm')]
 if arm=='d':assert not h[...,S:].any() and not ph[...,S:].any()
 steps=(450,850,1510)[k];losses=[]
 gen=T.Generator().manual_seed(seed*10+k)
 classes=T.from_numpy(np.concatenate([f['cls'] for f in files]))
 salience=T.from_numpy(np.concatenate([f['salience'] for f in files]))
 proc=T.from_numpy(np.concatenate([f['absolute'] for f in files]))
 if arm=='s':
  # Only absolute outcomes. Additional heads estimate escape and continuation or absolute public process.
  y[:,:,1]=y[:,:,0];y[:,:,2]=y[:,:,3];y[:,:,6:8]=proc[:,:,:2];y[:,:,8]=y[:,:,0];y[:,:,9:13]=proc
 if arm in 'rd':
  # paired empirical contingency table, no gradients from empty conditioning sets
  base=y[:,0:1,0]
  y[:,:,12]=(y[:,:,23]/base.clamp_min(1.e-6)).clamp(0,1)
  y[:,:,6]=(y[:,:,22]/(1-base).clamp_min(1.e-6)).clamp(0,1)
  y[:,:,7]=(y[:,:,0]<=.25).float()
 visits=T.zeros(4)
 drawn=np.zeros(4,int)
 for j in range(steps):
  ix=T.randint(len(x),(32,),generator=gen)
  drawn+=np.bincount(classes[ix].numpy(),minlength=4)
  label=y[ix,:,:13];mask=m[ix];a=mask[:,:,0].float();n=a.sum(1,True)
  z=model(x[ix],h[ix],mask);p=z.sigmoid()
  loss=nn.functional.binary_cross_entropy_with_logits(z[:,:,:13],label,reduction='none')*T.tensor([2.,1.,1.,1.,.3,.3,.3,.3,1.,1.,1.,1.,1.])
  if arm!='s':
   loss[:,:,1]*=label[:,:,8]
   loss[:,:,2]*=label[:,:,8]*label[:,:,1]
  if arm in 'rd':
   den=label[:,0:1,0]
   loss[:,:,6]*= (2/.3)*(1-den)
   loss[:,:,12]*=2*den
   loss[:,0,0]*=2
   loss[:,:,7]*=low
   loss[:,0,6]=0;loss[:,0,12]=0
  def center(d,valid):return d-(d*valid).sum(1,True)/valid.sum(1,True).clamp_min(1)
  hs=h[ix].clone();hs[...,S:]=0
  summary=model(x[ix],hs,mask)[:,:,0].sigmoid()
  pre=model(px[ix],ph[ix],pm[ix])[:,:,0].sigmoid()
  valid=a*(x[ix,:,29]==0)*pm[ix,:,0]
  y0=label[:,:,0]
  prior=pre+p[:,:,13]*(summary-pre)
  gated=prior+p[:,:,14]*(p[:,:,0]-prior)
  full=T.where(valid.bool(),gated,p[:,:,0])
  gain=p[:,:,8]*p[:,:,1]*(2*p[:,:,2]-1)
  if arm in 'rd':
   # Link relative predictions and train absolute incumbent separately.
   base=p[:,0:1,0].detach()
   gain=(1-base)*p[:,:,6]-base*p[:,:,12]
   gain=T.cat([T.zeros_like(gain[:,:1]),gain[:,1:]],1)
  pair=gain-(y0-y0[:,:1])
  basic=loss.sum(-1)+(pair.square() if arm!='s' else 0)+.5*((summary-y0).square()+(pre-y0).square()*valid)+(full-y0).square()
  rel=center(full-y0,a).square()+center(p[:,:,3]-label[:,:,3],a).square()
  # Proper per-menu score for a proposed change vs each reference. Fixed references, no gradient rewards moving them.
  advantage=0.
  for ref in (pre,summary):
   shift=center(gated-ref.detach(),valid)
   residual=center(y0-ref.detach(),valid)
   advantage=advantage+shift.square()-2*shift*residual
  obj=((basic+(3*relative if arm in 'rd' else 0)*rel)*a/n).sum(1).mean()
  obj+=((6*relative if arm in 'rd' else int(arm=='x'))*(advantage*valid).sum(1)/valid.sum(1).clamp_min(1)).mean()
  if arm in 'rd':
   jump=center(gated-pre.detach(),valid)
   obj+=6*shrink*((jump.square()*valid).sum(1)/valid.sum(1).clamp_min(1)).mean()
  # Uniform background plus discovery- and rank-focused terms. No confirmation in selectors.
  with T.no_grad():
   allpairs=a[:,:,None]*a[:,None,:]*(1-T.eye(K))
   screen=allpairs*salience[ix]
   challengers=a.bool().clone();challengers[:,0]=False
   front=T.zeros_like(a)
   for score in (full,summary,T.where(pm[ix,:,0],pre,summary),gain):
    front.scatter_(1,score.masked_fill(~challengers,-T.inf).topk(2,1).indices,1.)
   front*=a
   top=allpairs*front[:,:,None]*front[:,None,:]
   def norm(mask):return mask/mask.sum((1,2),keepdim=True).clamp_min(1.e-8)
   pairmask=norm(allpairs)+.75*norm(screen)+norm(top)
   screen=(screen>0).float()
   visits+=T.stack([allpairs.sum(),screen.sum(),top.sum(),(screen*top).sum()])/2
  def contrast(err):
   squared=(err[:,:,None]-err[:,None,:]).square()
   return (pairmask*squared).sum((1,2)).mean()
  if arm!='s':obj+=2*contrast(full-y0)+4*contrast(pair)
  if arm in 'rd':
   # Within-menu ranking loss on verified histories, equal weight to each eligible root
   has_prior=((h[ix,:,:,32]>0)&(h[ix,:,:,31]>0)&mask).any((1,2))
   sq=(pair[:,:,None]-pair[:,None,:]).square()
   obj+=2*((pairmask*sq).sum((1,2))*has_prior).mean()
   if rank:
    # Competing challengers only. Common incumbent and same 12 worlds.
    eligible=challengers.float()
    weights2=eligible[:,:,None]*eligible[:,None,:]
    w2=norm(weights2)+.75*norm(weights2*salience[ix])+norm(weights2*top)
    for col,opportunity in ((6,1-den),(12,den)):
     e=p[:,:,col]-label[:,:,col]
     obj+=3*((w2*(e[:,:,None]-e[:,None,:]).square()).sum((1,2))*opportunity[:,0]).mean()
  opt.zero_grad();obj.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
  losses.append(float(obj.detach()))
 w={a:b.detach().numpy() for a,b in model.state_dict().items()}
 file=out/f'{rep}{arm}{k}.npz';np.savez(file,**w)
 with T.no_grad():
  a=int(m[0,:,0].sum());b=int(m[0,0].sum())
  diff=np.abs(model(x[:1],h[:1],m[:1]).sigmoid()[0,:a].numpy()-net(w,x[0,:a].numpy(),h[0,:a,:b].numpy())).max()
  assert diff<2e-5
 return dict(rep=rep,k=k,arm=arm,seed=seed,steps=steps,counts=np.bincount(classes.numpy(),minlength=4).tolist(),drawn=drawn.tolist(),pair_visits=visits.int().tolist(),params=sum(v.size for v in w.values()),menus=len(x),loss=[np.mean(losses[:50]),np.mean(losses[-50:])],infer_err=float(diff),sha=digest(file))
def train(out,base):
 out.mkdir()
 journal=[];starts=[0,256,640,1024]
 with Pool(11) as pool,Pool(4) as learners:
  for k in range(3):
   for rep in range(3):
    pack={a:[] for a in ARMS}
    jobs=[(str(out),rep,k,i,a,base) for i in range(starts[k],starts[k+1]) for a in ARMS]
    with (out/f'practice{rep}{k}.jsonl').open('x') as log:
     for r,a,rec,b in pool.map(sample,jobs,chunksize=3):
      pack[a].extend(rec)
      log.write(json.dumps([r,a,b],separators=(',',':'))+'\n')
    if k:
     from extra546 import augment
     augment(pool,out,rep,k,base,pack)
    for a in ARMS:batchfile(out/f'{rep}{a}{k}.data.npz',pack[a])
    stamp('practice',rep,k,len(jobs))
    jobs=[(out,rep,k,a,base) for a in ARMS]
    records=list(learners.map(fit,jobs))
    put(out/f'fit{rep}{k}.json',records)
    journal+=records;stamp('trained',rep,k,[round(v['loss'][1],4) for v in records])
 put(out/'terminal.json',journal)
 from use546 import generate
 generate(out,base,0)
 from natural546 import calibrate
 calibrate(out,base)
 generate(out,base,1)
 stamp('frozen',digest(out/'terminal.json'))

