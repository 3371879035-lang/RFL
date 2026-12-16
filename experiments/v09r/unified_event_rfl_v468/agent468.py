from native468 import *
import torch,copy
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
def P(pg):return tuple(tuple(c) for c in pg)
def prog(pg):
 v=np.zeros((2,16),'f')
 for i,(e,a) in enumerate(pg):v[i,4*e+a]=1
 return v.ravel()
def state(z):
 h=256 if max(z['n'],max(z['trigger']))>14 else 14
 return np.array([*z['y'],z['n']/256,*[min(t,20)/20 for t in z['trigger']],*[(t+1)/256 for t in z['when']],*[(t+1)/256 for t in z['marked']]],'f')
def mem0():return dict(held=(),claim={},value={},record={},last=())
def evidence(ans):
 if ans is None:return np.zeros(11,'f')
 a,b=ans;return np.r_[a['y'],b['y'],np.subtract(b['y'],a['y']),a['n']/256,b['n']/256].astype('f')
def inp(env,z,p,ans,mem,q):
 local=np.array(mem['claim'].get(p,[0.,0.]),'f')
 return np.r_[float(env),state(z),prog(p),prog(q),prog(mem['held']),evidence(ans),local,np.array(mem['record'].get(q,[0.]*4),'f')].astype('f')
class Net(nn.Module):
 def __init__(self):
  super().__init__();self.net=nn.Sequential(nn.Linear(128,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64),nn.SiLU(),nn.Linear(64,9))
 def forward(self,x):return self.net(x)
def candidates(z,p):
 atoms=[(e,a) for e,t in enumerate(z['when']) if t>=0 for a in range(4)]
 tab=dict.fromkeys([(),p]+[(x,) for x in atoms])
 if len(p)==1:tab.update(dict.fromkeys([p+(x,) for x in atoms if x[0]!=p[0][0]]))
 return list(tab)
def pick(net,role,env,z,p,ans,mem,cal=None):
 opts=candidates(z,p)
 with torch.no_grad():out=net(torch.tensor(np.stack([inp(env,z,p,ans,mem,q) for q in opts]))).numpy()
 pr=1/(1+np.exp(-out[:,:3].clip(-20,20)));diff=np.tanh(out[:,3:6]);chainprob=1/(1+np.exp(-out[:,6].clip(-20,20)));surv=1/(1+np.exp(-out[:,7].clip(-20,20)))
 if role=='ordinary':score=pr@np.array([.2,.2,.6])+.055*surv
 else:
  ref=z if ans is None else ans[1];w=np.r_[.18+.35*(1-np.array(ref['y'][:2])),.75]
  score=diff@w+.22*pr[:,2]+.055*surv
  if ans is not None and repair(*ans):score+=np.array([float(len(q)==2 and q[:1]==p) for q in opts])*chainprob*2.5
 for j,q in enumerate(opts):
  ev=mem['record'].get(q)
  if ev:score[j]+=.40*np.dot(ev[:3],[.2,.2,.6])
 j=int(np.argmax(score));q=opts[j]
 if cal is None:prob=pr[j]
 else:prob=1/(1+np.exp(-np.clip(np.array(cal)[:,0]+np.array(cal)[:,1]*out[j,:3],-24,24)))
 return dict(pg=q,logits=out[j,:3].tolist(),prob=prob.tolist(),value=float(score[j]),address=[z['when'][e] for e,a in q])
def update(mem,p,ans):
 if ans is None:return []
 a,b=ans;d=np.subtract(b['y'],a['y']);gain=signed(b['y'])-signed(a['y']);old=mem['held'];dropped=[]
 if not p:return dropped
 old_claim=np.array(mem['claim'].get(p,[0.,0.]));fired=any(b['hit'])
 # Ignorance is not contradiction. Only fired, paired observations can revoke a claim.
 new=old_claim*.50+d[:2] if fired else old_claim;mem['claim'][p]=new.tolist()
 oldv=mem['value'].get(p,0.);v=oldv*.5+gain if fired else oldv;mem['value'][p]=v
 mem['record'][p]=[*((.5*np.array(mem['record'].get(p,[0.]*4)[:3])+.5*d).tolist()),1.]
 for i in range(2):
  if old_claim[i]>0 and new[i]<=0:dropped.append(i)
 if old==p and v<=0 and gain<0:mem['held']=();dropped.append(2)
 elif v>0 and gain>0 and (not old or v>=mem['value'].get(old,0)):mem['held']=p
 mem['last']=p
 return dropped
def question(net,role,env,z,mem,cal=None):
 chosen=pick(net,role,env,z,(),None,mem,cal)
 # Paid recheck if a transferred claim has decision value and a new public outcome disagrees.
 old=mem['held'] or mem['last']
 if old and (mem['value'].get(old,0)>0 or max(mem['claim'].get(old,[0,0]))>0) and (not z['y'][2] or (np.array(mem['claim'].get(old,[0,0]))*(1-np.array(z['y'][:2]))).sum()>0):
  q=fixed(net,env,z,old,mem,cal);return q
 return chosen
def fixed(net,env,z,q,mem,cal):
 with torch.no_grad():v=net(torch.from_numpy(inp(env,z,(),None,mem,q)))[0:3].numpy()
 l=v if cal is None else np.array(cal)[:,0]+np.array(cal)[:,1]*v
 return dict(pg=q,logits=v.tolist(),prob=(1/(1+np.exp(-l.clip(-24,24)))).tolist(),value=None,address=[z['when'][e] for e,a in q])
def chain_kind(env,p,q,z):
 if z is None:return 'none'
 o,d,u,b=z;targets=repair(o,d)
 if not targets or not b['y'][2] or (env==0 and q[1][0]!=2) or (env==1 and q[1][0]!=2):return 'none'
 dh=d['hit'][0];h=b['hit'];uh=u['hit'][0]
 if not dh or not uh:return 'none'
 if not u['y'][2] and all(h) and h[1][0][0]<h[0][0][0]:return 'synergy'
 if env==0 and u['y'][2] and any(uh[0][0]<o['marked'][i] and u['bypass'][i] and b['bypass'][i] for i in targets):return 'prevention'
 return 'none'

