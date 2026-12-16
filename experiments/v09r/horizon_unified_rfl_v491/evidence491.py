"""Finite hierarchical model; separate baseline and dependence nuisance in EACH matched encounter."""
import numpy as np,functools
# Equal mass quantiles of Jeffreys baseline marginals; uniform feasible p11 conditional on p0,p1
p=np.sin((np.arange(32)+.5)*np.pi/64)**2
u,v=(x.ravel() for x in np.meshgrid(p,p))
delta=v-u
h=np.linspace(-1,1,81)
prior=np.exp(-.5*(h/.5)**2);prior/=prior.sum()
node,weights=np.polynomial.legendre.leggauss(8)
j=np.maximum(0,u+v-1);joint=j[:,None]+((np.minimum(u,v)-j)[:,None]*(node+1))/2
cells=np.stack([1-u[:,None]-v[:,None]+joint,v[:,None]-joint,u[:,None]-joint,joint],-1)
@functools.lru_cache(4096)
def like(ct,c):
 n,x,m,y=ct
 a=u**x*(1-u)**(n-x)*v**y*(1-v)**(m-y)
 if c:a=a*((cells**np.array(c)).prod(2)@(weights/2))
 return a
@functools.lru_cache(4096)
def step(mu,tau,ct,c):
 w=np.exp(-.5*((delta[:,None]-mu-h)/tau)**2)
 w/=w.sum(0)
 a=w*like(ct,c)[:,None]
 return a.sum(0),a[delta>.05].sum(0)
def history_info(prev,tau,detail=False):
 a=prior.copy()
 for ep,mu,ct,c in prev:
  a*=step(mu,tau,tuple(ct),tuple(c))[0];a/=a.sum()
 if detail:return a
 mean=h@a
 return float(((h-mean)**2)@a),float(mean)
def joint_post(strata,tau):
 a=history_info(strata[:-1],tau,True)
 ep,mu,ct,c=strata[-1];l,r=step(mu,tau,tuple(ct),tuple(c))
 return float((a@r)/(a@l))

def marginal(ct,c):
 a=like(ct,c);a=a/a.sum()
 return [float(a[k].sum()) for k in (delta>.05,abs(delta)<=.05,delta<-.05)]
