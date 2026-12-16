from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.append(str(D.parent/'centered_transfer_rfl_v493'))
import engine as G
from engine import *
from plant527 import read,check,put,dump,jobs,raw,sha
D=Path(__file__).resolve().parent
WID=168
CUT=166
def dense(x,w,k):
 return x@w[k+'.weight'].T+w[k+'.bias']
def relu(x):return np.maximum(x,0)
def branch(w,m,x):
 a=relu(dense(relu(dense(m,w,'ev.0')),w,'ev.2'))
 b=relu(dense(relu(dense(x,w,'op.0')),w,'op.2'))
 k,v=np.split(dense(a,w,'kv'),2,axis=-1)
 z=(dense(b,w,'query')@k.T)/12
 z[:,m[:,75]==0]=-1e4
 p=np.exp(z-z.max(1,keepdims=True));u=(p/p.sum(1,keepdims=True))@v
 raw=dense(relu(dense(relu(dense(np.concatenate((u,b,u*b),1),w,'mix.0')),w,'mix.2')),w,'mix.4')
 # exact centered representation, probabilities bounded by a single positive radial rescaling
 g=raw[:,11:14].mean(0);mu=prob(g[0])
 d=prob(raw[:,2]);d-=d.mean()
 alpha=min(1.,mu/max(1e-6,-d.min()),(1-mu)/max(1e-6,d.max()))
 p=np.clip(mu+alpha*d,1e-6,1-1e-6);raw[:,2]=np.log(p/(1-p))
 raw[:,9:11]+=g[1:]-raw[:,9:11].mean(0)
 return raw[:,:11],raw[:,14:15]
def head(w,m,x,summary=False):
 # x holds previous and latest replay; the previous view never sees new states.
 last=np.count_nonzero(m[:,75])-1
 if last<=0 or m[last-1,-1]!=m[last,-1]:
  return branch(w,m,x[:,:X])[0]
 mm=m.copy();mm[last,76:CUT]=0
 sx=np.concatenate([x[:,:BASE],x[:,X:]],1)
 s,_=branch(w,mm,sx)
 if summary:return s
 f,g=branch(w,m,x[:,:X])
 return s+prob(g)*(f-s)
def prob(a,temp=1.):return 1/(1+np.exp(-np.clip(a/temp,-30,30)))
@functools.lru_cache(5)
def load(name):
 if not name:return None
 with np.load(D/(name+'.npz')) as w:return dict(w)

oldpoint=G.point
def point(s,q,paid,t):
 p=oldpoint(s,q,paid,t)
 if p:p['prior']=interaction(getattr(s,'prior',None),p['Q'])
 return p
G.point=point
def collect(r):
 z=run(r,None,'train')
 for p in z['pts']:
  p['xpost']=np.c_[p['xpost'],p['x'][:,BASE:]]
  p['x']=np.c_[p['x'],p['prior']]
 return z
def forecast(self,Q,h,i=None):
 m=history(self.M,self.j);x=xq(self,Q,h,i or self.i)
 return head(load(self.name),m,np.c_[x,interaction(getattr(self,'prior',None),Q)])
G.State.forecast=forecast
G.load=load
oldtake=G.State.take
def take(self,*a,**k):
 self.prior=self.latest
 return oldtake(self,*a,**k)
G.State.take=take
def plan(r):
 z=run(r,'sr','transfer')
 if z['pts']:
  p=z['pts'][0];pre=p['x'];post=p['xpost']
  xx=np.c_[post,pre[:,BASE:]]
  used={u[0] for j,b in enumerate(z['blocks']) for u in b['ledger'] if j<p['block'] or j==p['block'] and u[-1]<=p['t']}
  p['free']=[i for i in p['free'] if p['Q'][i] not in used]
  prior=np.c_[pre,p['prior']]
  p['pred']={n:prob(head(load(w),m,x,sv)[:,2]).astype(float) for n,w,m,x,sv in (
   ('pre','sr',p['pre'],prior,False),('summary','sr',p['post'],xx,True),('full','sr',p['post'],xx,False),('strong','ss',p['post'],xx,False))}
 return z,run(r,'ss','ab')
def grade(pair):
 pts=pair[0]['pts'];y=[]
 if pts:
  p=pts[0];c=p['context']
  y=[labels(c,incumbent(c),p['Q'],t,p['ev'])[0][:,2] for t in range(30000,30008)]
 future=[]
 for z in pair:
  future.append([[roll(context(z['root'],j,int(j>=4)),t,b['plan'])['y'][2] for t in range(901,905)] for j,b in enumerate(z['blocks'])])
 return np.array(y),np.array(future)
if __name__=='__main__':
 check('space.lock')
 assert read('gateB.json')['passed']
 if sys.argv[1]=='fit':
  put('parity.json',jobs(parity,read('space_roots.json')['wire']))
  dump('spacefit.pkl',jobs(collect,read('space_roots.json')['train']))
