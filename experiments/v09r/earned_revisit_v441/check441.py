from learner441 import *
def main():
 lock=rd(W/'fit'/'lock.json');L=Library()
 with np.load(W/'fit'/'dev.npz') as f:x,z=f['x'][0],f['z'][0]
 task=L.task(x);fresh=Expert(task,lock['k']);old=fresh
 for t,q in enumerate(SOURCE):old=old.updated(q,int(z[0,t,q]))
 maxerr=0.;n=0
 for adapt in (True,False):
  h=Belief(old,fresh,.61,adapt);inc=1;paid=39
  for q in (-1,1,fullq(0,1)):
   res=h.scores(inc,paid,[q])[q];pq=[1.] if q<0 else h.forecast(q)[:NC if q<4 else NZ];toll=0 if q<0 else sum(w*e.c[q] for w,e in zip((h.rho,1-h.rho),h.e));val=0.
   for ob,pr in enumerate(pq):
    g=h if q<0 else h.read(q,ob);best=-np.inf
    for v in range(4):
     if v==inc:continue
     p=fullq(inc,v);pc=sum(w*e.c[p] for w,e in zip((g.rho,1-g.rho),g.e));rate=0.
     for y,py in enumerate(g.forecast(p)):
      if py==0:continue
      Rate=g.read(p,y).gain(inc,v);rate+=py*max(0,Rate);n+=1
     best=max(best,rate*max(0,1-(paid+toll+pc)/B))
    val+=pr*best
   maxerr=max(maxerr,abs(val-res['value']))
 assert maxerr<1e-10;wr(W/'math_check.json',dict(max_abs_error=maxerr,explicit_confirm_only_branches=n,source=dig(Path(__file__)),solver=dig(W/'learner441.py'),utc=time.time()));print(n,maxerr,flush=True)
if __name__=='__main__':main()

