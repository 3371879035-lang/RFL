from plant518 import *
# No latent features: the ninth dimension is elapsed public tick within the episode.
def observed(v):
 return [(*s,i) for i,s in enumerate(v['state'])]
def trial(sp,q=(),cap=14):
 e=W.v.Session(sp,W.v.Identity(),None)
 S=[];R=[];B=[];F=[]
 while e.live and len(R)<cap:
  fr,_=e.inspect();x=list(fr.x[1:9]);a=fr.base
  b=step(q,x+[len(R)],a)
  S.append(x);R.append(a);B.append(b)
  e.override=(len(R)-1,b) if a!=b else None
  e.step();F.append(e.trace[-1].at.action)
 return dict(state=S,request=R,submitted=B,executed=F,hits=[i for i,(a,b) in enumerate(zip(R,B)) if a!=b],bit=None if e.live else int(e.finish().result))
def active(v):
 # all closed intervals using observed endpoints plus one-sided and unconditional
 r=v['request'];u=v['submitted'];S=observed(v)
 for src in sorted(set(r)):
  T=[i for i,x in enumerate(r) if x==src]
  for j in range(9):
   levels=sorted({S[i][j] for i in T})
   for lo in [-100]+levels:
    for hi in levels+[100]:
     if hi<lo:continue
     ids=[i for i in T if lo<=S[i][j]<=hi]
     for d in range(4):
      if any(u[i]!=d for i in ids):yield src,j,lo,hi,d
def rank(v,qs):
 # Group active interventions by earliest changed action.
 S=observed(v);by={}
 for q in qs:
  a,j,lo,hi,d=q
  t=next(t for t,r in enumerate(v['request']) if r==a and lo<=S[t][j]<=hi and v['submitted'][t]!=d)
  x=S[t];old=v['submitted'][t]
  up=d>old
  sign=v['bit']==2 or (v['bit']==0 and x[0]<4)
  target=(3 if up else 1)
  relevant=j in ((2,3,5,8) if up else (0,4,8))
  key=(up!=sign,not relevant,abs(d-target),t if up else -x[0],t,q)
  by.setdefault((t,d),[]).append((key,q))
 values=[sorted(g) for g in by.values()]
 return [q for i in range(max(map(len,values),default=0)) for k,q in sorted(g[i] for g in values if len(g)>i)]
