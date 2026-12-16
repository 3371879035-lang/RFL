# Numerical identity test, not an environment observation or a study arm.
from fit445 import *
r=np.random.default_rng(445083);x=r.normal(size=(38,3,6));y=r.normal(size=(38,4));w=1+r.random(38);f=np.arange(38)<26
A=rawmom(x,y,w,f);C=rawmom(x,y,w,~f);b,g=ridge(A,C);P=w[~f]/w[~f].sum();err=[]
for k,(i,j) in enumerate(AP):
 u=(x[~f]-A[1])@(b[:,i]-b[:,j]);e=(y[~f,i]-y[~f,j]-(A[2][i]-A[2][j]))[:,None]
 direct=P@(e**2-(e-u)**2).mean(1);err.append(abs(g[k]-direct))
assert max(err)<1e-12;print('max absolute error',max(err))

