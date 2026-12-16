from actor437 import Bank,F,mem,np,rd,dig,U
from world437 import HOME,wr,Path
import time
def main():
 b=Bank();ids=mem('cal');X=mem('all_x');m=mem('all_m');y=mem('all_branch');nr=mem('neighbors');grid=[.5,1,2,4,8,16,32,np.inf];loss=np.zeros(len(grid));n=0;rng=np.random.default_rng(437271)
 for a in ids:
  s=b.scene(X[a],4,nr[a]);d,_=s.initial();perm=rng.permutation(32);s.first(d,m[a,perm[0],d]);ww=s.w
  for v in range(3):
   C=s.C[:,v];o=y[a,perm[1],2+v];o2=y[a,perm[2],2+v];dest=y[a,perm[3:],2+v];w=ww*C[:,o];w/=w.sum()
   for i,k in enumerate(grid):
    p=C if np.isinf(k) else (k*C+np.eye(9)[o])/(k+1);p1=w@p;w2=w*p[:,o2];w2/=w2.sum()
    p2=w2@(C if np.isinf(k) else (k*C+np.eye(9)[o]+np.eye(9)[o2])/(k+2));loss[i]-=(np.log(np.maximum(p1[dest],1e-18))+np.log(np.maximum(p2[dest],1e-18))).sum()
   n+=len(dest)*2
 j=int(loss.argmin());wr(F/'calibration.json',dict(complete=True,grid=[None if np.isinf(k) else k for k in grid],selected=None if j==len(grid)-1 else grid[j],loss=(loss/n).tolist(),n=n,roots=len(ids),utc=time.time(),training=dig(F/'trained.json'),code=dig(Path(__file__))))
if __name__=='__main__':main()

