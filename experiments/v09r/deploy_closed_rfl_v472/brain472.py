from env472 import *
def inputs(v,opts,fact,mask='full'):
 f=np.zeros(64) if fact is None else np.array(fact,float).copy()
 if mask=='sealed':f[:]=0
 if mask=='summary':f[4:]=0
 return np.array([list(v)+list(q)+list(f)+[float(mask!='sealed' and fact is not None)] for q in opts],np.float32)
def train():
 import torch,copy
 from torch import nn
 torch.set_num_threads(1);torch.manual_seed(472);data=read('fit.json');X=[];Y=[];compar=[]
 for z in data:
  base=len(X);K=len(z['q']);ix={}
  for m in (0,1):
   for j in (0,1):
    for view in ('full','summary','sealed'):
     obs=z['facts'][m][j];xx=inputs(z['v'],z['x'],obs,view);ix[m,j,view]=len(X);X.extend(xx)
     for i in range(K):
      ls=[a[i] for a in z['d'][m]];ff=[l['n'] for l in ls if not l['y'][2]]
      Y.append([*np.mean([l['y'] for l in ls],0),(sum(ff)/len(ff)/256 if ff else .55),len(ff)/4])
  for j in (0,1):
   for a in range(K):
    for b in range(a):compar.append([ix[m,j,'full']+k for m in (0,1) for k in (a,b)])
 X=torch.tensor(np.stack(X));Y=torch.tensor(np.array(Y),dtype=torch.float32);pairs=np.array(compar)
 n=nn.Sequential(nn.Linear(X.shape[1],80),nn.Tanh(),nn.Linear(80,48),nn.Tanh(),nn.Linear(48,4));nets=[n,copy.deepcopy(n)]
 opts=[torch.optim.AdamW(net.parameters(),lr=.001) for net in nets];rng=np.random.default_rng(472)
 for step in range(900):
  I=rng.integers(len(X),size=192);P=pairs[rng.integers(len(pairs),size=64)];idx=np.r_[I,P.flatten()]
  for k,(net,opt) in enumerate(zip(nets,opts)):
   o=net(X[idx]);p=o.sigmoid();y=Y[idx];loss=nn.functional.binary_cross_entropy_with_logits(o[:,:3],y[:,:3])+((p[:,3]-y[:,3]).square()*y[:,4]).mean()
   if k==0:
    pp=p[len(I):,:3].reshape(-1,2,2,3);yy=y[len(I):,:3].reshape(-1,2,2,3);d=(pp[:,:,0]-pp[:,:,1])-(yy[:,:,0]-yy[:,:,1]);loss+=1.5*d.square().mean()+2*(d[:,0]-d[:,1]).square().mean()
   opt.zero_grad();loss.backward();opt.step()
 for net,name in zip(nets,['rfl','ordinary']):
  a={}
  for j in (0,2,4):a['w'+str(j)]=net[j].weight.detach().numpy();a['b'+str(j)]=net[j].bias.detach().numpy()
  np.savez(D/(name+'.npz'),**a)
 save('fitstat.json',dict(roots=len(data),steps_per_arm=sum(d['steps'] for d in data),params=sum(p.numel() for p in n.parameters()),updates=900))
@W.functools.lru_cache(None)
def model(role):return dict(np.load(D/(role+'.npz')))
def predict(role,v,x,fact=None,mask='full'):
 a=inputs(v,x,fact,mask);n=model(role)
 for j in ('0','2','4'):
  a=a@n['w'+j].T+n['b'+j]
  if j!='4':a=np.tanh(a)
 return 1/(1+np.exp(-a))
def statement(z,m,view):
 j={'full':(m,0),'summary':(m,0),'sealed':(m,0),'repeat':(m,1),'wrong':(1-m,0)}[view];f=z['facts'][j[0]][j[1]];mask=view if view in ('summary','sealed') else 'full';qs=[z['x'][k] for k in z['pair']]
 def delta(f):
  a,b=predict('rfl',z['v'],qs,f,mask);return (a[:3]-b[:3]).astype(float)
 d=delta(f);effects=[]
 if mask=='full':
  for k in range(4):
   tmp=f.copy();tmp[4+15*k:19+15*k]=[0.]*15
   effects.append(float((d-delta(tmp))[2]))
 k=int(np.argmax(np.abs(effects))) if effects and max(map(abs,effects))>1e-7 else None
 return dict(delta=d.tolist(),sign=int(np.sign(d[2])) if abs(d[2])>.04 else 0,window=k,window_facts=f[4+15*k:19+15*k] if k is not None else None,mask_effect=effects[k] if k is not None else 0.)
if __name__=='__main__':train()


@W.functools.lru_cache(None)
def coef():
 a=np.array([p['y'] for z in read('fit.json') for mm in z['d'] for tape in mm for p in tape],float);a-=a.mean(0);X=a[:,:2]
 return np.linalg.solve(X.T@X+50*np.eye(2),X.T@a[:,2])