import engine as e
from gather import *
def case(r):
 c=context(r);o=incumbent(c);v=roll(c,2,o,receipt=True)
 g=candidates(v,o);Q=[o]+select_diverse(g,12,random.Random(r))
 assert len(Q)>2
 old=e.roll
 def denied(*args,**kwargs):raise AssertionError('physical query in historical replay')
 e.roll=denied
 try:rel=interaction(v,Q)
 finally:e.roll=old
 assert not rel[0,1] and np.all(rel[1:,1]==1)
 assert np.array_equal(rel,interaction(v,Q[::-1])[::-1])
 h=evtime(v);k=h if h>=0 else v['n']-1
 assert all((g[q][0]<k)==bool(rel[i,2]) for i,q in enumerate(Q) if i)
 w=load('r1');s=State(c,[],'r1');s.take(o,0,2)
 qs=s.menu();m=history(s.M,0);x=xq(s,qs,768,o)
 pre=head(w,m,x);s.take(qs[-1],0,3)
 assert np.array_equal(pre,head(w,m,x))
 return dict(r=r,n=len(Q)-1,early=int(rel[:,2].sum()),hazard=h)
if __name__=='__main__':
 rows=list(map(case,roots('wire')))
 print(rows);put('interactions.json',rows)
