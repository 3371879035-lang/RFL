# Independent scalar replay: explicitly hold out source and confirmation tape from all future summands.
from common440 import *
from value440 import Pairs
def main():
 lib=Library();f=W/'history'/'lastfield_0.npz'
 with np.load(f) as arr:
  # First non-flat area target, chosen only to test arithmetic on a nontrivial case, never to estimate performance.
  for i in range(len(arr['id'])):
   p=Plan(lib.mixture(lib.prep(arr['x'][i]),arr['r'][i,0]),int(arr['c'][i,0]),int(arr['v'][i]),int(arr['y'][i,0]));z=arr['z'][i];c=arr['p'][i];fast=Pairs(z,c).labels(p)
   if np.max(abs(fast[:,-1]))>1.e-7 and np.max(fast[:,0])>0:break
  else:raise AssertionError('no nontrivial numeric stress case')
  vs=np.c_[np.zeros(40),U[z[:,LOCAL:]]];v0=p.nomination(0,0);err=0.;raw=np.zeros((15,7))
  for j in range(1,NQ):
   sums=np.zeros(7)
   for s in range(40):
    ob=int(z[s,j-1]);v=p.nomination(j,ob)
    for t in range(40):
     if t==s:continue
     a=p.act(j,ob,v,int(z[t,LOCAL+v-1]));b=p.act(0,0,v0,int(z[t,LOCAL+v0-1]))
     nc=p.paid+int(c[s,j-1])+int(c[t,LOCAL+v-1]);nd=p.paid+int(c[t,LOCAL+v0-1]);u=np.arange(40);u=u[(u!=s)&(u!=t)]
     g=vs[u,a];d=vs[u,b];L=1-nc/B;M=1-nd/B
     sums+=np.array([a!=b,(L*np.maximum(g-d,0)).mean(),(L*np.maximum(d-g,0)).mean(),((L-M)*d).mean(),(nc-nd)/B,(g-d).mean(),(L*g-M*d).mean()])
   raw[j-1]=sums/(40*39)
  err=float(abs(raw-fast).max());assert err<2.e-10
  wr(W/'math_check.json',dict(historical_root=int(arr['id'][i]),purpose='paired algebra, not evidence count',queries=15,distinct_ordered_triplets_per_query=59280,raw_routes=15*59280,max_abs_error=err,code=dig(Path(__file__)),fast_code=dig(W/'value440.py')));print(err)
if __name__=='__main__':main()

