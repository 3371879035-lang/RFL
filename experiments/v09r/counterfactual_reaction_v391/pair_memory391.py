"""A vs B stays evidence even when the agent had considered C. A vs C must be tried, not inferred."""
from scope_rule391 import effective
def observe_pair(H,v,side,ya_minus_yb):
 n,d=H.get((v,side),(0,0));H[v,side]=(n+1,d+ya_minus_yb)
def node(P,H,R,nom):
 z=[(H.get((v,0),(0,0))[0]+H.get((v,1),(0,0))[0],R[v]['floor'],-v,s) for v,s in P.items() if v in R and effective(R[v]['a'],nom)!=effective(R[v]['b'],nom)]
 if not z:return -1,-1
 n,_,v,s=max(z);return (-v,s) if n else (-1,-1)
def offer(H,R,v,s,orig,nom,edge):
 if v<0:return dict(within=orig,side=orig,pool=orig,bridged=orig,bridged_pool=orig),False
 a,b=R[v]['a'],R[v]['b'];x=H.get((v,s),(0,0))[1];both=sum(H.get((v,k),(0,0))[1] for k in (0,1));pick=lambda d:a if d>0 else b if d<0 else orig;u=pick(x);w=pick(both)
 within=effective(orig,nom) in (effective(a,nom),effective(b,nom))
 def bridged(r,pool):
  if r==orig or effective(r,nom)==effective(orig,nom):return orig
  if within:return r
  if pool:d=sum(edge.get((v,j,orig,r),(0,0))[1] for j in (0,1))
  else:d=edge.get((v,s,orig,r),(0,0))[1]
  return r if d>0 else orig
 return dict(within=u if within else orig,side=u,pool=w,bridged=bridged(u,False),bridged_pool=bridged(w,True)),not within
def update(edge,v,s,orig,r,d):
 key=v,s,orig,r;n,sv=edge.get(key,(0,0));edge[key]=(n+1,sv+d)
