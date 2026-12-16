"""Implementation-only checks: compare vectorized Bellman planning with literal enumeration."""
from common414 import *
from actor414 import plan,kernel,DU,observe
def check():
 rg=np.random.default_rng(41497);p=rg.dirichlet(np.ones(16),size=(3,4));w=rg.dirichlet(np.ones(3));q=1;u0=-1;m=4;P=plan(p,w,q,u0);mu=p@DU;err=0.
 for a in range(m):
  for o in range(16):
   for b in range(m):
    total=0.
    for u1 in range(16):
     k=samekeep(q,u0,a,int(DU[o]),b,int(DU[u1]))
     if k>=0:total+=sum(w[z]*p[z,a,o]*p[z,b,u1]*mu[z,k] for z in range(len(w)))
    err=max(err,abs(total-P['J'][a,o,b]))
 assert err<1e-12 and np.all(P['values']+1e-12>=P['J'].sum(1).max(1));print('Bellman max absolute discrepancy',err)
if __name__=='__main__':check()

