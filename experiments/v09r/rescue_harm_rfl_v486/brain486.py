from features486 import *
roles=['rfl','ordinary','scalar']
def history(H):
 rows=[]
 for a in H:
  vis=a['seq'] is not None
  rows.append([*(np.ravel(a['seq']) if vis else [0]*90),*a['origin'],*a['summary'],*a['executed'],a['hit'],a['local'],int(vis)])
 return np.array(rows,'f')
def dataset(rows):
 R=[];Q=[];Y=[];wt=[]
 for z in rows:
  y=np.array(z['targets']);m=y.mean(0);n=z['n'];H=z['hist'];h=history(H)
  target=[]
  for j in range(len(m)):
   f=y[:,j,2]==0
   w=y[:,j,5];pos=w>=0
   target.append([*m[j,:3],y[f,j,3].mean() if f.any() else .5,m[j,4],w[pos].mean() if pos.any() else -1, m[j,6],m[j,7]])
  R.append(np.stack([h,history([hide(a) for a in H]),history([H[0],*map(hide,H[1:])])]))
  Q.append(np.pad(np.asarray(z['ds']),((0,14-len(m)),(0,0))))
  Y.append(np.pad(np.asarray(target),((0,14-len(m)),(0,0))))
  # Oversample informative training contexts but retain ties.
  gap=np.ptp(y[:2,:n,2].mean(0));ok=np.sign(y[:2,:n,2].mean(0)-m[0,2])*np.sign(y[2:,:n,2].mean(0)-m[0,2])
  wt.append(1+2*gap*(ok>0).any())
 return [np.array(x,'f') for x in (R,Q,Y)],np.array(wt)
def train(rows,updates=4000):
 import torch,copy
 from torch import nn
 import torch.nn.functional as F
 torch.set_num_threads(1);torch.manual_seed(486);ts=time.time_ns()
 arr,weights=dataset(rows);weights[-128:]=0;hist,q,y=map(torch.tensor,arr)
 # 4 outcomes share each exogenous tape; do not multiply marginal rates.
 paired=np.zeros((len(rows),14,14,2),'f')
 for z,row in enumerate(rows):
  t=np.asarray(row['targets'])[:,:,2];a=t.shape[1]
  mat=t.T@(1-t)/len(t)
  paired[z,:a,:a]=np.stack((mat,mat.T),axis=-1)
 paired=torch.tensor(paired)
 class Net(nn.Module):
  def __init__(self):
   super().__init__();self.e=nn.Linear(hist.shape[-1],48);self.ask=nn.Linear(144,48);self.trunk=nn.Linear(48*3+144,64);self.out=nn.Linear(64,5);self.branch=nn.Linear(288,48);self.aux=nn.Linear(48,12)
  def forward(self,h,x,n):
   v=self.e(h).tanh();u=self.ask(x).tanh()
   score=(v*u[:,None,:]).sum(-1)*.35
   w=score.masked_fill(torch.arange(4)[None,:]>=n[:,None],-1.e6).softmax(1)
   c=torch.cat([(w[:,:,None]*v).sum(1),v[:,0],v[torch.arange(len(n)),n-1],x],1)
   return torch.cat([self.out(self.trunk(c).tanh()),self.aux(self.branch(c.detach()).tanh())],1)
 model=Net();nets=[model,copy.deepcopy(model)];opt=[torch.optim.AdamW(m.parameters(),lr=.0012) for m in nets]
 rnd=np.random.default_rng(486);N=128;sz=np.array([len(z['ds']) for z in rows]);cs=np.array([z['n'] for z in rows])
 for step in range(updates):
  r=rnd.choice(len(rows),N,p=weights/weights.sum());n=rnd.choice([1,2,3,4],N,p=[.25,.12,.13,.50]);mode=rnd.choice(3,N,p=[.7,.12,.18])
  limit=np.where((mode==0)&(n==4),sz[r],cs[r]);j=rnd.integers(limit);i=rnd.integers(np.maximum(1,limit-1));i+=(i>=j)&(limit>1);i=np.where((j>0)&(rnd.random(N)<.45),0,i)
  J=y[r,j];I=y[r,i];t=J[:,:3];diff=t-I[:,:3];h=hist[r,mode];x=torch.cat([q[r,j],q[r,i]],1);n=torch.tensor(n)
  for k,(m,o) in enumerate(zip(nets,opt)):
   a=m(h,x,n)
   loss=F.binary_cross_entropy_with_logits(a[:,:3],t)+((1-t[:,2])*(a[:,3].sigmoid()-J[:,3])**2).mean()+.3*F.binary_cross_entropy_with_logits(a[:,4],J[:,4])
   mask=J[:,5]>=0
   if mask.any():loss+=F.binary_cross_entropy_with_logits(a[mask,12],J[mask,5])
   pairs=J[:,7]>=0
   if pairs.any():
    aux=J[pairs]
    loss+=F.mse_loss(a[pairs,13].tanh(),aux[:,6].clip(-1,1))+.25*F.binary_cross_entropy_with_logits(a[pairs,14],aux[:,7],pos_weight=torch.tensor(10.))
   if k==0:
    with torch.no_grad():before=m(h,x,(n-1).clip(min=1))[:,5:8].tanh()
    d=a[:,5:8].tanh();res=a[:,8:11].tanh()
    loss+=2*F.mse_loss(d,diff)+F.mse_loss(res,(diff-before)*(n>1)[:,None])
    g=diff[:,2];loss+=(g.abs()*F.softplus(-a[:,11]*g.sign())+.2*(a[:,11].tanh()-g)**2).mean()
   else:
    loss+=F.binary_cross_entropy_with_logits(a[:,5:8],t)+F.binary_cross_entropy_with_logits(a[:,8:11],I[:,:3])+F.binary_cross_entropy_with_logits(a[:,11],t[:,2])
   target=paired[r,j,i] if k==0 else torch.stack([t[:,2],I[:,2]],1)
   loss+=F.binary_cross_entropy_with_logits(a[:,15:17],target)
   o.zero_grad();loss.backward();o.step()
 checks=[]
 for m,role in zip(nets,roles):
  path=D/('short_'+role+'.npz');assert not path.exists()
  np.savez(path,**{k:v.detach().numpy() for k,v in m.state_dict().items()})
  true=m(h,x,n).detach().numpy()
  err=max(float(abs(forward(role,h[k,:n[k]].numpy(),x[k:k+1].numpy())[0]-true[k]).max()) for k in range(N));assert err<2e-5;checks.append(err)
 # fit post-model conditional repair and heterogeneity only on held out roots
 scales={}
 for role in roles[:2]:
  xa=[];events=[];squares=[]
  for z in rows[-128:]:
   h=history(z['hist'][:1]);q0=z['ds'][0];n0=z['n']
   u=forward(role,h,np.array([d+q0 for d in z['ds'][:n0]],'f'))[0]
   for y in z['targets']:
    for j,l in enumerate(y[:n0]):
     if l[5]>=0:xa.append(float(u[j,12]));events.append(l[5])
   dy=np.array(z['targets'])[:,:n0,2];d=dy-dy[:,0:1]
   if n0>1:squares.extend(((d.mean(0)-np.tanh(u[:,7]))**2-d.var(0,ddof=1)/4)[1:])
  from scipy.optimize import minimize
  x0=np.array(xa);ev=np.array(events)
  def obj(w):
   k=w[0]+w[1]*x0
   return np.sum(np.logaddexp(0,k)-ev*k)+3*(w@w)
  w=minimize(obj,[0.,.1],bounds=[(-4,4),(0.,2.)]).x
  scales[role]=dict(logit=w.tolist(),n=len(ev),hits=int(sum(ev)),tau=float(np.sqrt(np.clip(np.mean(squares),.01,.25))))
 put('head.json',scales)
 put('short_fit.json',dict(start=ts,end=time.time_ns(),updates=updates,parameters=sum(p.numel() for p in model.parameters()),roots=len(rows),physical=sum(z['steps'] for z in rows),inference_max_error=checks))
@functools.lru_cache(None)
def params(role):return dict(np.load(D/('short_'+('ordinary' if role=='scalar' else 'rfl' if role=='ablate' else role)+'.npz')))
def sig(x):return 1/(1+np.exp(-np.clip(x,-35,35)))
def forward(role,h,x):
 p=params(role)
 def lin(a,k):return a@p[k+'.weight'].T+p[k+'.bias']
 v=np.tanh(lin(h,'e'));u=np.tanh(lin(x,'ask'));s=.35*u@v.T;w=np.exp(s-s.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
 z=np.c_[w@v,np.broadcast_to(np.r_[v[0],v[-1]],(len(x),96)),x]
 return np.c_[lin(np.tanh(lin(z,'trunk')),'out'),lin(np.tanh(lin(z,'branch')),'aux')],w
@functools.lru_cache(None)
def head(role):
 k='ordinary' if role=='scalar' else 'rfl' if role=='ablate' else role
 return dict(read('head.json')[k],tau=read('tau.json')[k])
def residual(role,H,ds,i):
 h=history(H);x=np.array(ds,'f');x=np.c_[x,np.broadcast_to(x[i],x.shape)]
 a,w=forward(role,h,x);p=sig(a);d=p[:,:3]-p[i,:3]
 if role=='rfl':
  pre=np.tanh(forward(role,h[:-1],x)[0][:,5:8]) if len(h)>1 else np.tanh(a[:,5:8])
  vals=[np.tanh(a[:,5:8])-d,pre+np.tanh(a[:,8:11])-d,np.tanh(a[:,11:12])-d]
 else:
  vals=[p[:,5:8]-p[:,:3],p[:,5:8]-p[:,8:11]-d,p[:,11:12]-p[:,:3]]
 z=np.stack(vals,2)
 flags=np.stack([p[:,4],p[:,12],p[:,14],np.tanh(a[:,13]),np.full(len(p),len(H)>1),np.ones(len(p))],1)
 z=(z[:,:,:,None]*flags[:,None,None,:]).reshape(len(p),3,-1)
 return p,a,w,z
@functools.lru_cache(None)
def weights(role):return np.array(read('fusion.json')['rfl' if role=='rfl' else 'ordinary']['gate'])
def context_gate(p,H):
 a=p[:,2];s=H[0]['summary'];last=H[-1]['summary']
 return np.c_[np.ones(len(p)),a,a*a,p[:,4],np.tile([s[2],s[3],last[2],last[3],len(H)>1],(len(p),1))]
def repair_x(ds,h,p):
 z=np.asarray(ds);dt=z[:,65];r=z[:,66]
 return np.c_[np.ones(len(z)),dt,r,dt<0,np.minimum(dt,0),r<.05,z[:,56:65],z[:,11:22],h['summary'][3]*np.ones(len(z)),p[:,12],p[:,4],p[:,2]]
@functools.lru_cache(None)
def gateparams(role):return {k:np.asarray(v) for k,v in read('fusion.json')['rfl' if role in ('rfl','ablate') else 'ordinary'].items()}
def transition_features(a,p,i):
 # Calibration of the two conditional transitions: i fails -> q wins, i wins -> q fails.
 l=np.log(p.clip(.001,.999)/(1-p).clip(.001,.999))
 return np.c_[np.ones(len(l)),a[:,15:17],l,np.full(len(l),l[i]),a[:,4],np.tanh(a[:,7])]
def fit_transitions(X,Y):
 from scipy.optimize import minimize
 # Transition counts (R,H) relative to opportunities (O fails,O wins).
 coef=[]
 for k in range(2):
  mass=Y[:,2+k];t=Y[:,k]
  def loss(b):
   u=X@b
   return (mass@np.logaddexp(u,0)-t@u+2*b[1:]@b[1:],X.T@(mass*sig(u)-t)+np.r_[0,4*b[1:]])
  coef.append(minimize(loss,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B').x)
 return np.array(coef)
def predict(role,H,ds,i):
 p,a,w,z=residual(role,H,ds,i)
 fix=np.zeros_like(p[:,:3]) if role=='ablate' else (z*weights(role)).sum(2)
 table=gateparams(role)
 fix*=np.clip(context_gate(p,H)@table['alpha'],0,1)
 repair=sig(repair_x(ds,H[0],p)@table['conditional'])
 p[:,:3]=np.clip(p[:,:3]+fix,0,1)
 base=float(p[i,2])
 trans=sig(transition_features(a,p[:,2],i)@table['trans'].T)
 trans[i]=0.
 # Ordinary absolute outcome learner has the same output shape and calibrates its own marginals.
 if role=='rfl':p[:,2]=base+(1-base)*trans[:,0]-base*trans[:,1]
 d=p[:,:3]-p[i,:3];offset,slope=head(role)['logit']
 return dict(trans=trans,inter=np.tanh(a[:,13]),joint=p[:,14],repair=repair,prob=p[:,:3].astype(float),dur=p[:,3],support=p[:,4],delta=d,change=fix,pointer=w)
def gating(rows):
 out={}
 for role in roles[:2]:
  data=[]
  for z in rows[-128:]:
   for n in [1,4]:
    m=z['n'] if n==1 else len(z['ds']);i=0 if n==1 else z['n']-1
    p,a,w,X=residual(role,z['hist'][:n],z['ds'][:m],i)
    target=np.array(z['targets'])[:,:m,:3].mean(0)
    data.append((X,target-p[:,:3],context_gate(p,z['hist'][:n])))
  U,V,_=map(np.vstack,zip(*data[:160]));gate=[]
  for j in range(3):
   x=U[:,j];gate.append(np.linalg.solve(x.T@x+np.eye(x.shape[1])*2,x.T@V[:,j]).tolist())
  U,V,C=map(np.vstack,zip(*data[160:]));alpha=[]
  for j in range(3):
   x=C*(U[:,j]@gate[j])[:,None];alpha.append(np.linalg.solve(x.T@x+.05*np.eye(x.shape[1]),x.T@V[:,j]))
  # Conditional repair regression. One row per eligible common tape, not all failures.
  xx=[];yy=[]
  for z in rows[:-128]:
   ix=z['n'];ds=z['ds'][:ix]
   p=sig(forward(role,history(z['hist'][:1]),np.array([q+ds[0] for q in ds],'f'))[0])
   feat=repair_x(ds,z['hist'][0],p)
   for a in z['targets']:
    for j in range(ix):
     if a[j][5]>=0:xx.append(feat[j]);yy.append(a[j][5])
  X=np.stack(xx);Y=np.array(yy);from scipy.optimize import minimize
  def obj(w):
   q=X@w
   return np.logaddexp(0,q).sum()-q@Y+3*w[1:]@w[1:],X.T@(sig(q)-Y)+np.r_[0,6*w[1:]]
  model=minimize(obj,np.zeros(X.shape[1]),jac=True,method='L-BFGS-B')
  CX=[];CY=[]
  for v in rows[-128:]:
   for n in (1,2,4):
    m=v['n'] if n<4 else len(v['ds']);i=0 if n==1 else v['n']-1
    h=v['hist'][:n];p,a,w,X0=residual(role,h,v['ds'][:m],i)
    P=(p[:,:3]+(X0*gate).sum(2)*np.clip(context_gate(p,h)@np.array(alpha).T,0,1)).clip(0,1)
    t=np.asarray(v['targets'])[:,:m,2];b=t[:,i:i+1]
    ids=np.arange(m)!=i
    CX.extend(transition_features(a,P[:,2],i)[ids])
    CY.extend(np.stack([((1-b)*t).sum(0),(b*(1-t)).sum(0),np.full(m,(1-b).sum()),np.full(m,b.sum())],1)[ids])
  co=fit_transitions(np.asarray(CX),np.asarray(CY))
  out[role]=dict(trans=co.tolist(),counts=np.sum(CY,axis=0).tolist(),gate=gate,alpha=np.array(alpha).T.tolist(),conditional=model.x.tolist(),n=len(V),raw=(V**2).mean(0).tolist(),fit=((V-(U*gate).sum(2))**2).mean(0).tolist())
 put('fusion.json',out)
if __name__=='__main__':
 rows=read('short_samples.json');train(rows);gating(rows)
