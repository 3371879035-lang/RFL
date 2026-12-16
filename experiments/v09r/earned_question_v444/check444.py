"""Check joint updating and all 30 independent confirmation exits using a scalar posterior on a historical practice context, without another simulation."""
from run444 import *
def main():
 lib=Library();a=BothAtlas(lib);old=np.load(OLD/'bank'/'part_0.npz');x=old['x'][0];at,c,ids=a.lookup(x);e0=Expert(at,4);h=mode(e0.updated(4,3).updated(6,12),e0,.62,'active').read(COMMON,2);co=Composer(h,2,40,c);q0=co.best([[5,2,0],[9,1,2]]);q=Signed(co,q0,a,ids);k=0;err=0.
 for g in GAM:
  for lev,like,price in ((1,q.left,q.lp),(2,q.j,q.full)):
   tb=q.table(lev,g)
   for cell in range(like.shape[1]):
    L0=like[:,cell]**g;es=[];n=[]
    for ex in h.e:
     w=ex.w*L0;es.append(Expert(at,4,w/w.sum(),ex.n));n.append(w.sum())
    from learner441 import Belief
    post=Belief(*es,h.rho*n[0]/(h.rho*n[0]+(1-h.rho)*n[1]));v=post.nominate(2,40+price);assert v==tb['v'][cell];T=fullq(2,v);err=max(err,abs(post.forecast(T)-tb['p_confirmation'][cell]).max())
    for z in range(30):assert bool(post.read(T,z).gain(2,v)>0)==tb['keep'][cell,z];k+=1
    if lev==2:assert np.allclose(L0,(q.left[:,cell//2]**g)*((like[:,cell]/q.left[:,cell//2])**g))
 assert err<1e-12;wr(N/'numeric.json',dict(confirm_decisions=k,p_error=float(err)));print(k,err,flush=True)
if __name__=='__main__':main()
