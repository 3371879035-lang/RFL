from composer443 import *
from learner441 import Belief
def main():
 lib=Library();A=Atlas(lib);x=np.load(H/'bank'/'part_0.npz')['x'][0];t,c=A.task(x);fr=Expert(t,4);old=fr.updated(6,17).updated(4,13);h=mode(old,fr,.61,'active').read(COMMON,17);co=Composer(h,2,40,c);q=co.best([[7,2,0],[9,1,2]]);err=0.;nn=0
 for g in GAM:
  rr=co.table(q,g)
  for z in (0,1):
   ll=(q.p if z else 1-q.p)**g;es=[];den=[]
   for ex in h.e:
    u=ex.w*ll;den.append(u.sum());es.append(Expert(t,4,u/u.sum(),ex.n))
   post=Belief(*es,h.rho*den[0]/(h.rho*den[0]+(1-h.rho)*den[1]));v=post.nominate(2,40+q.price);assert v==rr['v'][z]
   for j,a in enumerate(co.v):err=max(err,float(np.max(abs(post.forecast(fullq(2,a))-rr['pm'][z,j]))))
   for y in range(30):
    got=post.read(fullq(2,v),y).gain(2,v)>0;assert got==rr['keep'][z,y];nn+=1
 assert err<1e-12;data=dict(tests=nn,maximum_forecast_error=err,code=dig(H/'composer443.py'));wr(H/'numeric.json',data);print(enc(data))
if __name__=='__main__':main()

