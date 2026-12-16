"""Compare the vectorized decision value with explicit enumeration on a development root; not a research outcome."""
from actor437 import Bank,mem,F,np,norm,U
from world437 import wr,HOME,WAIT,PR,SW,Q,dig,Path
def main():
 b=Bank();ix=mem('dev')[0];s=b.scene(mem('all_x')[ix],4.,mem('neighbors')[ix]);d,_=s.initial()
 # Use a actually seen live prefix; this is only an arithmetic comparison using development history.
 m=next((int(z) for z in mem('all_m')[ix,:,d] if z%5),int(mem('all_m')[ix,0,d]));s.first(d,m);sc=s.score();v=sc['focus'];worst=0.;values=0
 for q in np.flatnonzero(s.legal):
  a=0.;ticket=s.question(q,v);H=np.array(ticket['h']);Z=np.array(ticket['p']);cond=np.array(ticket['when']);np.testing.assert_allclose(H@cond,Z,atol=1e-12)
  for z,prob in enumerate(Z):
   if prob==0:continue
   w,n=s.observe(q,z);V0=[]
   for vv in (1,2,3):
    post=0.
    for yy,pp in enumerate(s.forecast(w,n)[vv-1]):
     if pp<=0:continue
     ww,n2=s.update(w,n,vv,yy);post+=pp*max(0.,float(s.forecast(ww,n2)[vv-1]@U))
    V0.append(post)
   a+=prob*max(V0);values+=1
  worst=max(worst,abs(float(sc['gain'][q])-max(0.,a-sc['base'])))
 assert worst<1e-10
 wr(F/'enumeration.json',dict(complete=True,queries=int(s.legal.sum()),positive_probability_branches=values,max_abs_error=worst,source=dig(Path(__file__))))
if __name__=='__main__':main()

