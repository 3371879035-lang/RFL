import os,sys,json,hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parent/'chained_spatial_rfl_v471'))
import world471 as W
import numpy as np
def seed(*x):return W.N.ar.w.seed('472',*x)
def save(f,x):
 with (D/f).open('x',encoding='utf8') as o:o.write(W.N.ar.js(x))
def read(f):return json.loads((D/f).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def dig(x):return W.N.ar.dig(x)
def roots(k,n):return range(k*10**12,k*10**12+n)
def inc(c):return (int(3*(seed(c[0],'inc')%2)),*W.EMPTY)
def make(c,t):
 r,e,change,mode=c;ood=int(r//10**12!=2420 and r%2==0);mi=(seed(r,'map')+change)%(4 if ood else 8);ep=4*mi+ood
 # Mode is a native dynamics input, independently intervened on AFTER matched natural initialization.
 w=W.W.World(W.N.bank(),seed(r,e,'spawn'),'eval',ep);w.mode=int(mode)
 w.uniform=W.W.rng_for(seed(r,e,t),'physical').random(w.uniform.shape);return w
# Private process bindings only; imported module on disk is untouched.
W.make=make;W.base=inc
def ctx(r,e=0,ch=0,m=None):return (r,e,ch,(seed(r,'law')%2)^ch if m is None else m)
def roll(c,t,q,cap=256,sp=False):return W.roll(c,t,tuple(q),cap=cap,receipt=sp)
def brief(z):return dict(y=z['y'],n=z['n'],rh=z['routehit'],lh=z['localhit'])
def prefix(c):
 z=roll(c,0,inc(c),32,True);return z
def menu(v,loc):
 # Same public grammar on both sides: local-only, two hazard anchors and two concrete branch exits.
 pos=tuple(v['path'][-1]);ss=v['sites'];anchor=tuple(ss[-1]['xy']) if ss else tuple(v['path'][0])
 sites=[s for s in ss if s['ex']];routes=[(2,*pos,28),(2,*anchor,30),(2,*anchor,23)]
 if sites:
  s=sites[len(sites)//2];routes.extend([(2,*s['xy'],s['ex'][0]),(2,*s['xy'],s['ex'][-1]+8)])
 return list(dict.fromkeys([(loc,*W.EMPTY),(2,*W.EMPTY)]+routes))
def receipt(z):
 s=np.asarray(z['spatial'],float);ans=[*z['y'],z['n']/256]
 # Each segment carries visible bearings, explicit masks, displacements and junction geometry.
 for l in np.array_split(s,4):
  if len(l)==0:ans.extend([0.]*15);continue
  t=l[-1];ans.extend([1.,*list((t[2:4]-s[0,:2])/32),l[:,5].mean(),l[:,6].mean(),*(l[:,7:9]*l[:,9,None]).mean(0)/10,l[:,9].mean(),*(l[:,10:12]*l[:,12,None]).mean(0)/10,l[:,12].mean(),*l[:,13:21:2].mean(0)/7])
 return ans
def public(v):
 f=v['spatial'];return [v['n']/32,*np.asarray(v['path'][0])/63,*np.asarray(v['path'][-1])/63,min(1,len(v['sites'])/6),*np.mean(np.array(f)[:,13:21],axis=0)/7]
def action(v,q):
 return [*np.eye(4)[q[0]],int(q[1]>=0),int(q[3]>=16),(q[1]-v['path'][-1][0])/64 if q[1]>=0 else 0,(q[2]-v['path'][-1][1])/64 if q[2]>=0 else 0,*np.eye(8)[q[3]%8],q[3]/33]

