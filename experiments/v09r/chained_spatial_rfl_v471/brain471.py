from world471 import *
from spatial471 import vector,SIZE
import torch,copy
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
def summary(z):
 if z is None:return [0]*7
 return [*z['y'],z['n']/256,*[(t+1)/256 for t in z['when']],1.]
def spec(q,v):
 if q[1]<0:return [0.]*36
 s=min(v['sites'],key=lambda s:site_dist(q[1:3],s['xy'])) if v['sites'] else None
 return ([0.]*24 if s is None else s['feat'])+list(np.eye(8)[q[3]%8])+[q[1]/63,q[2]/63,0 if s is None else s['t']/256,1.+int(q[3]>=8)]
def mem0():return dict(held=None,local={},routes={},history={},geom=None,last=None)
def feat(v,ans,m,p,q,b,mode='full'):
 prox=[]
 for z in (v,ans[0] if ans else None,ans[1] if ans else None):
  t=z['ev'][0] if z else None
  prox.extend([(t[j]-q[j+1])/32 if t and q[1]>=0 else 0. for j in (0,1)])
 basic=np.array([*summary(v),*summary(ans[0] if ans else None),*summary(ans[1] if ans else None),*np.eye(4)[b[0]],*np.eye(4)[p[0]],*np.eye(4)[q[0]],*spec(q,v),*m['history'].get(q,[0.,0.,0.]),m['local'].get(q[0],0.),m['routes'].get(q,0.),*prox],'f')
 site=min(v['sites'],key=lambda s:site_dist(q[1:3],s['xy'])) if v['sites'] and q[1]>=0 else None
 return np.r_[basic,vector(ans[0] if ans and mode=='full' else None,site,q),vector(ans[1] if ans and mode=='full' else None,site,q)]
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.prior=nn.Sequential(nn.Linear(80,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU());self.out=nn.Linear(64,10);self.res=nn.Sequential(nn.Linear(2*SIZE+64,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,10));nn.init.zeros_(self.res[-1].bias);nn.init.zeros_(self.res[-1].weight)
 def forward(self,x):
  h=self.prior(x[...,:80]);a=self.out(h);space=x[...,80:];has=space[...,0:1];res=2*self.res(torch.cat([h.detach(),space],-1)).tanh()
  return (1-has)*a+has*(a.detach()+res)
def score(net,v,ans,m,p,opts,b,role,mode='full'):
 with torch.no_grad():o=net(torch.tensor(np.stack([feat(v,ans,m,p,q,b,mode) for q in opts]))).numpy()
 pr=1/(1+np.exp(-o[:,:3].clip(-20,20)));delta=np.tanh(o[:,3:6]);ch=1/(1+np.exp(-o[:,6:8].clip(-20,20)))
 s=pr@np.array([.2,.15,.65])+.04/(1+np.exp(-o[:,8].clip(-20,20)))
 if role=='rfl':
  s=s*.45+delta@np.array([.35,.15,.8])
  if ans and repair(*ans):
   chance=ch.sum(axis=1)
   s=s*.60+np.array([q[1]>=0 for q in opts])*chance*2.8
 for i,q in enumerate(opts):s[i]+=.35*m['routes'].get(q,0)+.1*m['local'].get(q[0],0)
 return s,o
def load(name):
 m=Net();m.load_state_dict(torch.load(D/name,weights_only=True));return m.eval()
def update(m,p,q,a,b):
 d=np.array(b['y'])-a['y'];g=utility(b)-utility(a)
 if q[0]!=p[0] and q[1:] ==p[1:]:m['local'][q[0]]=.5*m['local'].get(q[0],0)+float(d[0])
 m['routes'][q]=.5*m['routes'].get(q,0)+g;m['routes'][p]=.5*m['routes'].get(p,0)-g if p!=q else m['routes'][q]
 m['history'][q]=(.5*np.array(m['history'].get(q,[0]*3))+.5*d).tolist()
def remap(q,geom,v):
 if q is None or q[1]<0:return q
 if q[3]>=16:
  hs=hazards(v)
  return (q[0],*hs[0],q[3]) if hs else (q[0],*EMPTY)
 candidates=[s for s in menu(v) if q[3]%8 in s['ex']]
 if not candidates:return (q[0],*EMPTY)
 def dist(s):return float(np.mean((np.array(s['feat'])-geom)**2))
 s=min(candidates,key=dist);return (q[0],*s['xy'],q[3]) if dist(s)<.25 else (q[0],*EMPTY)

