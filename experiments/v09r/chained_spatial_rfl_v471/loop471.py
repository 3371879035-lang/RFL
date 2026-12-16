from fit471 import *
BUDGET=1536
def compact(z,space=False):
 if z is None:return None
 f=trim(z)
 if space:f['spatial']=z['spatial']
 return f
def short(v):return dict(end=v['path'][-1],**{k:v[k] for k in ('y','n','ev','when','sites')})
class Meter:
 def __init__(self):self.left=BUDGET;self.log=[]
 def take(self,c,t,p,kind,sp=False):
  if self.left<=0:return None
  z=roll(c,t,p,self.left,receipt=sp);self.left-=z['n'];self.log.append([kind,z['n'],z['y']]);return z if z['y'] is not None else None
 def clone(self):
  t=Meter();t.left=self.left;t.log=self.log.copy();return t
def actual(net,role,v,ans,m,p,opts,b,mode):
 s,o=score(net,v,ans,m,p,opts,b,role,mode);i=int(s.argmax());return opts[i],o[i]
def recalled(m,v):
 m=copy.deepcopy(m);src=m['held']
 if src is not None and src[1]>=0:
  dst=remap(src,m['geom'],v)
  if src!=dst and dst[1]>=0:
   m['routes'][dst]=.5*m['routes'].get(src,0.);m['history'][dst]=(.5*np.array(m['history'].get(src,[0.]*3))).tolist()
 return m
def begin(c,net,role,m,cal=None):
 meter=Meter();b=base(c);v=short(meter.take(c,0,b,'entry'));m=recalled(m,v);old=remap(m['held'],m['geom'],v) if m['held'] else b;opts=[(k,*EMPTY) for k in range(4) if (k,*EMPTY)!=old]
 if m['held']:opts += [(old[0],*rt) for rt in (routes(v)+regions(v,None)) if (old[0],*rt)!=old]
 p,o=actual(net,role,v,None,m,old,opts,b,'full');_,oh=actual(net,role,v,None,m,old,[old],b,'full')
 pre=dict(old=old,p=p,logit=o[:3].tolist(),source=m['held'])
 if cal is not None:pre['prob']=(1/(1+np.exp(-np.clip(np.array(cal)[:,0]+np.array(cal)[:,1]*o[:3],-25,25)))).tolist()
 return dict(pre=pre,v=v,key=N.ar.dig([v,pre]),meter=meter,m=m,fx=gate_x(v,m,old,p,o,oh,meter.left,1 if m['held'] else 0,None))
def gate_x(v,m,h,p,o,oh,left,stage,ans):
 pr=lambda v:1/(1+np.exp(-np.clip(v,-20,20)))
 g=pr(o[:3])-pr(oh[:3])
 dur=np.clip(pr(o[8])*256,12,256);dh=np.clip(pr(oh[8])*256,12,256)
 rh=(1-pr(oh[2]))/dh;rp=(1-pr(o[2]))/dur
 margins=[left*rh,left*rp,(left-dur-dh)*(rh-rp),(2-pr(o[2])-pr(oh[2]))-(dur+dh)*rh]
 return [int(stage==0),int(stage==1),int(stage==2),left/BUDGET,*v['y'],v['n']/256,*g,*pr(o[:3]),float(pr(o[8])),float(pr(oh[8])),float(h[1]>=0),float(p[1]>=0),m['routes'].get(p,0.),m['routes'].get(h,0.),float(bool(ans and repair(*ans))),float(utility(ans[1])-utility(ans[0])) if ans else 0.,*margins,margins[2]*int(stage==2),margins[3]*v['n']/256]
def pay(meter,c,t,h,p,k,sp):
 if meter.left<512:return None
 a=meter.take(c,t,h,k,sp);b=meter.take(c,t,p,k,sp);assert a and b
 return [compact(a,sp),compact(b,sp)]
def adopt(m,old,q,ans):
 if old==q or not ans:return old
 update(m,old,q,*ans)
 return q if (utility(ans[1])>utility(ans[0]) and ans[1]['y'][2]>=ans[0]['y'][2] and m['routes'][q]>m['routes'].get(old,0)) else old
def follow(c,net,role,st,ans,mode,left):
 m=copy.deepcopy(st['m']);v=st['v'];p=tuple(st['pre']['p']);old=tuple(st['pre']['old']);b=base(c);held=adopt(m,old,p,ans);opts=list(dict.fromkeys([held,p,old,(p[0],*EMPTY)]+[(p[0],*a) for a in (routes(v)+regions(v,ans))]))
 q,o=actual(net,role,v,ans,m,p,opts,b,mode);_,oh=actual(net,role,v,ans,m,p,[held],b,mode)
 return m,held,q,gate_x(v,m,held,q,o,oh,left,2,ans)
def prediction(gate,fx):
 a=np.array(fx);s=int(np.argmax(a[:3]));v=(a-gate['mean'])/gate['sd'];return float(np.r_[1.,v]@np.array(gate['coef'])+gate['bias'][s])
def decisions(c,net,role,st,gate,k=0):
 t=st['meter'].clone();p=tuple(st['pre']['p']);old=tuple(st['pre']['old']);g1=prediction(gate,st['fx']);ans=pay(t,c,11+k,old,p,'probe1',True) if g1>0 else None
 m=copy.deepcopy(st['m']);held=old;g2=None;ans2=None;q=old;h=old
 if ans:
  m,h,q,fx=follow(c,net,role,st,ans,'full',t.left);held=h;g2=prediction(gate,fx)
  if q!=h and g2>0:ans2=pay(t,c,32,h,q,'probe2',False);held=adopt(m,h,q,ans2)
 return finish(c,st,t,m,h,q,held,ans,ans2,g1,g2)
def finish(c,st,t,m,h,q,held,ans,ans2,g1,g2):
 old=tuple(st['pre']['old']);p=tuple(st['pre']['p'])
 contrad=bool((h!=old and ans and ans[0]['routehit']>=0) or (h==old and held!=old and ans2 and ans2[0]['routehit']>=0));src=st['pre']['source'];rev=bool(src and src[1]>=0 and old[1]>=0 and old[1:]!=held[1:] and contrad)
 m['held']=held if src or held!=old else None;m['geom']=np.array(min(st['v']['sites'],key=lambda s:site_dist(s['xy'],held[1:3]))['feat']) if held[1]>=0 and st['v']['sites'] else None
 j=0
 while t.left:t.take(c,90+j,held,'deploy');j+=1
 pair=lambda a:[trim(v) for v in a] if a else None
 return m,dict(key=st['key'],old=old,p=p,h=h,q=q,held=held,src=src,rev=rev,local_kept=bool(rev and old[0]==held[0]),ans=pair(ans),ans2=pair(ans2),g1=g1,g2=g2,log=t.log)
def expose(pairs,j,mode):
 if mode=='sealed':return None
 if mode=='summary':return [trim(z) for z in pairs[j]]
 return pairs[1-j if mode=='shuffle' else j]
MODES=('full','summary','shuffle','sealed')
def controlled(c,net,cal):
 st=begin(c,net,'rfl',mem0(),cal);t=st['meter'].clone();old=tuple(st['pre']['old']);p=tuple(st['pre']['p']);pairs=[pay(t,c,k,old,p,'assay',True) for k in (11,12)];rows=[]
 for j in (0,1):
  arm={}
  for mode in MODES:
   a=expose(pairs,j,mode)
   m,h,q,fx=follow(c,net,'rfl',st,a,'summary' if mode=='summary' else 'full',t.left)
   arm[mode]=dict(q=q,h=h,key=st['key'],charged=BUDGET-t.left)
  rows.append(arm)
 # only public record, never cached tensors
 return dict(pre=st['pre'],v=st['v'],key=st['key'],pairs=[[dict(trim(v),spatial=v['spatial']) for v in a] for a in pairs],rows=rows)
def mech(r,net,gate,cal):
 c=context(r);f=controlled(c,net,cal);st=begin(c,net,'rfl',mem0(),cal);src,orig=decisions(c,net,'rfl',st,gate);branches=[]
 for sh in (0,1):
  c=context(r,1,sh);st=begin(c,net,'rfl',src,cal);_,row=decisions(c,net,'rfl',st,gate);branches.append(row)
 return dict(root=r,f=f,src=orig,branches=branches)
def speed(r,nets,gates,cal):
 arms=[]
 for role,net,gate in zip(('rfl','ordinary'),nets,gates):
  m=mem0();bl=[]
  for j in range(8):
   c=context(r,j,int(j>=4));st=begin(c,net,role,m,cal);m,row=decisions(c,net,role,st,gate);bl.append(dict(v=st['v'],row=row))
  arms.append(bl)
 return dict(root=r,arms=arms)
def chains(r,f,start):
 c=context(r);p=tuple(f['pre']['p']);out=[]
 for j,arm in enumerate(f['rows']):
  opts=set(tuple(a['q']) for a in arm.values());by={q:[] for q in opts}
  for t in range(start+4*j,start+4*j+4):
   cache={}
   for q in opts:by[q].append(quad(c,t,p,q,cache))
  out.append({a:by[tuple(z['q'])] for a,z in arm.items()})
 return out
def four(c,pg,t):return [trim(roll(c,j,tuple(pg))) for j in range(t,t+4)]
def grade_mech(x):
 r=x['root'];return dict(root=r,forecast=four(context(r),x['f']['pre']['p'],7000),chains=chains(r,x['f'],7100),transfer=[[four(context(r,1,j),row[k],7200) for k in ('old','held')] for j,row in enumerate(x['branches'])])
def grade_speed(x):
 r=x['root'];bl=[]
 for j in range(8):
  c=context(r,j,int(j>=4));ps=[base(c),*[tuple(a[j]['row']['held']) for a in x['arms']]];d={p:four(c,p,7300) for p in set(ps)};bl.append([d[p] for p in ps])
 return dict(root=r,bl=bl)

