from plant400 import *
from itertools import product
def default_input(E,h,e):
 rid=E.force(h,e);d=E.recs[rid];return d
def trajectories(E,h,e,base,model):
 d=default_input(E,h,e);tr,rr=d['tr'],d['sub'];x=E.x(h);out={}
 for t in range(5,len(tr)):
  feat=inputs(x,e,t,st(tr,rr,t),st(base['tr'],base['sub'],t));out[t]=dict(x=feat,p=model.late(feat),nom=tr[t][1])
 return out
def eff(pred,act,nom,m=2):return 0. if act==nom else float(pred[m,act]-pred[m,4])
def early_rival(E,h,model,coin):
 b=int(E.b[h]);av=[int(v) for v in np.flatnonzero(E.z['legal'][h]) if v!=b];s=model.first_values(E.x(h),b)
 if not av:return b
 return av[int(coin[0]*len(av))%len(av)] if coin[1]<.5 else max(av,key=lambda a:(abs(s[1,a]-s[0,a]),s[1,a]))
def contrast(E,h,b,e,G,B,L,coin):
 cand=[]
 for t in sorted(G[e].keys()&G[b].keys()):
  for a in range(4):
   p0,p1=G[b][t],G[e][t]
   if a==p1['nom']:continue
   v=[eff(p0['p'],a,p0['nom']),eff(p1['p'],a,p1['nom'])];cand.append(dict(t=t,a=a,v=v,d=v[1]-v[0]))
 if e==b or len(cand)<2:return None
 if coin[2]<.25:q=cand[int(coin[3]*len(cand))%len(cand)]
 else:q=max(cand,key=lambda y:(round(abs(y['d']),10),max(y['v'])))
 rem=[v for v in cand if (v['t'],v['a'])!=(q['t'],q['a'])];distinct=[v for v in rem if v['t']!=q['t']] or rem;r=max(distinct,key=lambda y:((y['v'][1]>0)!=(y['v'][0]>0),abs(y['d'])))
 E.log('two_hypotheses',h,b,e,q,r,L.error.tolist(),L.eno)
 def measure(v):
  ids=[E.force(h,ar,v['t'],v['a']) for ar in (b,e)];return ids,[E.val(h,i)-B[ar] for i,ar in zip(ids,(b,e))]
 qids,val=measure(q);actual=val[1]-val[0];w=L.evidence(actual,[0,q['d']]);before=np.mean(r['v']);after=w@r['v'];E.log('revised_before_reserved',h,qids,val,w.tolist(),float(before),float(after),r['t'],r['a']);rids,ry=measure(r)
 return dict(q=q,r=r,qids=qids,qgain=val,rids=rids,rgain=ry,posterior=w,before=float(before),after=float(after))
def dense(E,h,arms,L,train,coin=None):
 b=int(E.b[h]);x=E.x(h);base=default_input(E,h,b);model=L.policy;B={e:E.val(h,default_input(E,h,e)['id']) for e in arms};G={e:trajectories(E,h,e,base,model) for e in arms};rival=next((e for e in arms if e!=b),b)
 conf=contrast(E,h,b,rival,G,B,L,coin) if coin is not None else None;surf={};ear={};arms0={}
 for e in arms:
  grid=G[e];surf[e]={};cache={};carries=np.zeros(3);aa_only=B[e]-B[b]
  for t,p in grid.items():
   ids=[E.force(h,e,t,a) for a in range(4)];delta=np.array([E.val(h,v)-B[e] for v in ids]);surf[e][t]=delta;cache[t]=ids
  for t in sorted(grid,reverse=True):
   p=grid[t];z=surf[e][t]
   for m in range(3):
    if train:L.late_row(p['x'][m],np.r_[z,0.,carries[m]])
    a=model.fired(p['p'][m])
    if a>=0:carries[m]=z[a]
  if train:
   L.early_row(x,e,aa_only,aa_only+carries[2]);L.factual(x,e,E.recs[E.force(h,e)]['end'])
  ear[e]=aa_only;arms0[e]=dict(only=E.force(h,e),by_time=cache,policy_delta=carries.copy())
 if train and conf:L.update_error(conf['qgain'][1]-conf['qgain'][0],[0.,conf['q']['d']])
 late=max([0]+[max(v) for v in surf[b].values()]);ef=max(ear.values());full=max([ef]+[ear[e]+max(v) for e in arms for v in surf[e].values()]);cross=[]
 for e in arms:
  if e==b:continue
  for t,u0 in surf[e].items():
   for a,val in enumerate(u0):
    second=surf[b].get(t,np.zeros(4))[a]
    if ear[e]<=0 and second<=0 and ear[e]+val>0:cross.append([int(e),t,a,int(ear[e]),int(second),int(ear[e]+val)])
 return dict(h=h,root=int(E.z['ids'][h]),b=b,ref=E.ref(h)['id'],arms=arms0,contrast=conf,opportunity=dict(early=int(ef),late=int(late),full=int(full),both_necessary=int(full>max(ef,late)),joint_only=int(full>0 and max(ef,late)<=0),crossover=cross))
def ordinary(E,sites,credits,L,rng):
 st0=E.count['runs']+E.nr.n;rows=[];index=0;start_steps=E.count['steps']+E.nr.steps
 while E.count['runs']+E.nr.n-st0<credits:
  rem=credits-(E.count['runs']+E.nr.n-st0);h=int(sites[index%len(sites)]);h=rows[-1]['h'] if rem==1 and h not in E.refs and rows else h;index+=1
  assert h in E.refs or rem>=2 # genuinely exact count including references
  bb=E.ref(h);x=E.x(h);b=int(E.b[h]);legal=np.flatnonzero(E.z['legal'][h]);pol=L.policy;co=rng.random(4);e=int(rng.choice(legal)) if co[0]<.5 else pol.early(x,b,E.z['legal'][h]);static=None
  if co[1]<.60:static=[-1,-1] if co[2]<.26 else [int(rng.integers(5,14)),int(rng.integers(4))]
  row=E.play(h,'ordinary',pol,'ordinary_practice',early=e,static=static);d=E.recs[row['id']];y=E.val(h,row['id']);tr,req=d['tr'],d['sub'];late=row['late'];effective=bool(late and late[1]!=tr[late[0]][1])
  L.early_row(x,e,np.nan if effective else y,y)
  if not effective:L.factual(x,e,d['end'])
  for t in range(5,len(tr)):
   if effective and t>late[0]:break
   own=st(tr,req,t)
   for m in (0,1):
    z=design(x,e,t,own,np.zeros(LIVE,'f'),m);target=np.full(6,np.nan,'f')
    if not effective:target[4]=target[tr[t][1]]=y;target[5]=0.
    elif t==late[0]:target[late[1]]=y
    else:target[5]=y-float(pol.late(z)[4])
    L.late_row(z,target)
  rows.append(dict(h=h,root=int(E.z['ids'][h]),ref=bb['id'],actual=row,utility=y))
 assert E.count['runs']+E.nr.n-st0==credits
 return dict(rows=rows,credits=credits,steps=E.count['steps']+E.nr.steps-start_steps)
def practice(E,L,O,rng,order,scout,phw):
 s=list(map(int,order[:scout]));a0=E.count['runs']+E.nr.n;t0=E.count['steps']+E.nr.steps;normal={}
 E.phase('ordinary_visible_then_choose');coin=rng.random(5)
 for h in s:
  b=int(E.b[h]);rid=E.force(h,b);r=E.ref(h);normal[h]=[rid,r['id'],E.recs[rid]['end']]
 can=[h for h in s if E.z['legal'][h].sum()>1] or s
 failures=[h for h in can if not normal[h][2]&int(E.z['g'][h])];interrogate=bool(failures) and phw%4!=0;options=failures if interrogate else can;h=int(rng.choice(options));b=int(E.b[h]);e=early_rival(E,h,L.policy,coin);E.log('investigate',h,b,e,coin.tolist(),interrogate,normal)
 E.phase('investigate');rec=dense(E,h,list(dict.fromkeys([b,e])),L,True,coin)
 for t in s:
  if t!=h:
   L.early_row(E.x(t),int(E.b[t]),0.,np.nan);L.factual(E.x(t),int(E.b[t]),normal[t][2])
 cr=E.count['runs']+E.nr.n-a0;sy=E.count['steps']+E.nr.steps-t0;E.phase('budget_matched_ordinary');other=ordinary(E,order[scout:],cr,O,rng)
 return dict(scouts=normal,selected=h,failure=interrogate,tree=rec,credits=cr,steps=sy,ordinary=other)
