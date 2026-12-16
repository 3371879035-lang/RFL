from fit469 import *
BUDGET=1536
def facts(z):return None if z is None else trim(z)
def shrink(v):return {k:v[k] for k in ('y','n','ev','when','sites')}
class Meter:
 def __init__(self):self.left=BUDGET;self.log=[]
 def run(self,c,t,p):
  if not self.left:return None
  z=roll(c,t,p,self.left);self.left-=z['n'];self.log.append([z['n'],z['y']]);return z if z['y'] is not None else None
def best(net,role,v,ans,m,p,opts,b):
 s,o=score(net,v,ans,m,p,opts,b,role);j=int(s.argmax());return opts[j],o[j],s
def recalled(m,v):
 m=copy.deepcopy(m);src=m['held']
 if src is not None and src[1]>=0:
  dst=remap(src,m['geom'],v)
  if src!=dst and dst[1]>=0:
   m['routes'][dst]=.5*m['routes'].get(src,0.)
   m['history'][dst]=(.5*np.array(m['history'].get(src,[0.]*3))).tolist()
 return m
def begin(c,net,role,m,cal=None):
 meter=Meter();b=base(c);v=meter.run(c,0,b);old=remap(m['held'],m['geom'],v) if m['held'] else b
 # Compare a remembered route to the strongest predicted feasible alternative; no private role id.
 m=recalled(m,v);opts=[(k,*EMPTY) for k in range(4) if (k,*EMPTY)!=old]
 if m['held']:
  opts+= [(old[0],*a) for a in routes(v) if (old[0],*a)!=old]
 p,logit,s=best(net,role,v,None,m,old,opts,b);_,ol,_=best(net,role,v,None,m,old,[old],b)
 a=1/(1+np.exp(-logit[:3]));h=1/(1+np.exp(-ol[:3]));gap=float((a-h)@np.array([.2,.15,.65]))
 # A symmetric two-point residual represents uncertainty about a proposed change. Units: deployment utility.
 width=.30 if p not in m['history'] else .16;avoided=.5*(max(0,gap+width)+max(0,gap-width));fee=.04*2*(256/(1+np.exp(-logit[8])))/BUDGET
 buy=avoided>fee;pre=dict(p=p,old=old,logit=logit[:3].tolist(),avoided=avoided,fee=float(fee),buy=buy,source=bool(m['held']))
 if cal is not None:pre['prob']=(1/(1+np.exp(-np.clip(np.array(cal)[:,0]+np.array(cal)[:,1]*logit[:3],-25,25)))).tolist()
 pairs=[]
 for i in (0,1):
  if buy:
   l=meter.run(c,11+i,old);r=meter.run(c,11+i,p);pairs.append((facts(l),facts(r)) if l and r else None)
  else:pairs.append(None)
 return dict(v=shrink(v),pre=pre,pairs=pairs,meter=meter,key=N.ar.dig([shrink(v),pre]))
def expose(st,k,mode):return None if mode=='sealed' or not all(st['pairs']) else st['pairs'][k if mode=='true' else 1-k]
def plan(c,net,role,m,st,k,mode):
 b=base(c);v=st['v'];m=recalled(m,v);p=tuple(st['pre']['p']);old=tuple(st['pre']['old']);ans=expose(st,k,mode);held=old;switched=False
 if ans:
  update(m,old,p,*ans)
  if utility(ans[1])>utility(ans[0]) and m['routes'].get(p,0)>m['routes'].get(old,0):held=p;switched=True
 opts=list(dict.fromkeys([held,p,old,(p[0],*EMPTY)]+[(p[0],*a) for a in routes(v)]))
 q,_,_=best(net,role,v,ans,m,p,opts,b)
 return m,held,q,switched
def finish(c,net,role,m,st,k=0,mode='true'):
 work,held,q,sw=plan(c,net,role,m,st,k,mode);old=tuple(st['pre']['old']);p=tuple(st['pre']['p']);meter=copy.deepcopy(st['meter']);preheld=held;pair=None
 if q!=held and meter.left>=2:
  a=meter.run(c,22,held);b=meter.run(c,22,q)
  if a and b:
   pair=[facts(a),facts(b)];update(work,held,q,a,b)
   if utility(b)>utility(a) and work['routes'].get(q,0)>work['routes'].get(held,0):held=q
 asked=q!=preheld
 # An old mapped route must actually alter an action on the contradictory trial.
 ans=expose(st,k,mode);negative=(sw and ans and ans[0]['routehit']>=0) or (pair and preheld==old and held!=old and pair[0]['routehit']>=0)
 revoked=bool(m['held'] and m['held'][1]>=0 and old[1]>=0 and held[1:]!=old[1:] and negative)
 work['held']=held if m['held'] or sw or held!=old else None
 if held[1]>=0:
  site=min(st['v']['sites'],key=lambda s:site_dist(s['xy'],held[1:3]));work['geom']=np.array(site['feat'])
 else:work['geom']=None
 j=0
 while meter.left:meter.run(c,90+j,held);j+=1
 return work,dict(key=st['key'],mode=mode,k=k,p=p,q=q,old=old,preheld=preheld,sw=sw,asked=asked,second=pair,held=held,revoked=revoked,local_kept=bool(revoked and old[0]==held[0]),log=meter.log)
def stage(st):return {k:st[k] for k in ('v','pre','pairs','key')}
def fold(c,net,cal):
 m=mem0();st=begin(c,net,'rfl',m,cal);rows=[];src=None
 for k in (0,1):
  arms={}
  for arm in ('true','sealed','shuffle'):
   w,row=finish(c,net,'rfl',m,st,k,arm);arms[arm]=row
   if k==0 and arm=='true':src=w
  rows.append(arms)
 return dict(**stage(st),rows=rows),src
def mech(r,net,cal):
 x,src=fold(context(r),net,cal);branches=[]
 for sw in (0,1):
  c=context(r,1,sw);st=begin(c,net,'rfl',src,cal);_,row=finish(c,net,'rfl',src,st);branches.append(dict(**stage(st),row=row))
 return dict(root=r,x=x,branches=branches)
def speed(r,nets,cal):
 arms=[]
 for role,net in zip(('rfl','ordinary'),nets):
  m=mem0();bl=[]
  for j in range(8):
   c=context(r,j,int(j>=4));st=begin(c,net,role,m,cal);m,row=finish(c,net,role,m,st);bl.append(dict(v=st['v'],row=row))
  arms.append(bl)
 return dict(root=r,arms=arms)
def evals(c,p,start):return [facts(roll(c,t,tuple(p))) for t in range(start,start+4)]
def mech_grade(x):
 r=x['root'];f=x['x'];c=context(r);p=tuple(f['pre']['p']);chain=[]
 for k,arms in enumerate(f['rows']):
  gr={}
  for z in set(tuple(row['q']) for row in arms.values()):gr[z]=[quad(c,7100+4*k+i,p,z) for i in range(4)]
  chain.append({arm:gr[tuple(row['q'])] for arm,row in arms.items()})
 return dict(root=r,forecast=evals(c,p,7000),chain=chain,transfer=[[evals(context(r,1,j),br['row'][k],7200) for k in ('old','held')] for j,br in enumerate(x['branches'])])
def speed_grade(x):
 r=x['root'];out=[]
 for j in range(8):
  c=context(r,j,int(j>=4));ps=[base(c),*[tuple(a[j]['row']['held']) for a in x['arms']]];got={p:evals(c,p,7300) for p in set(ps)};out.append([got[p] for p in ps])
 return dict(root=r,blocks=out)

