"""One entry, one read/plan/change transition for every use, including transfer challenges."""
from training468 import *
def budget(env):return 112 if env else 1024
class Meter:
 def __init__(self,n):self.left=n;self.log=[]
 def take(self,c,t,p):
  if not self.left:return None
  z=roll(c,t,p,self.left);self.left-=z['n'];self.log.append([z['n'],z['y']]);return compact(z) if z['y'] is not None else None
def begin(c,net,role,mem,cal=None):
 env=c[0];meter=Meter(budget(env));v=meter.take(c,0,());pre=question(net,role,env,v,mem,cal);p=P(pre['pg']);pairs=[]
 for k in (0,1):
  a=meter.take(c,11+k,());b=meter.take(c,11+k,p);pairs.append((a,b) if a and b else None)
 return dict(v=v,pre=pre,pairs=pairs,meter=meter,key=ar.dig([v,pre]))
def expose(pairs,k,mode):
 if mode=='sealed' or not all(pairs):return None
 return pairs[k if mode=='true' else 1-k]
def finish(c,net,role,mem,start,k=0,mode='true',cal=None):
 mem=copy.deepcopy(mem);t=copy.deepcopy(start['meter']);v=start['v'];p=P(start['pre']['pg']);ans=expose(start['pairs'],k,mode);initial=mem['held'];local0={a:[x>0 for x in v] for a,v in mem['claim'].items()};steps=[]
 def learn(q,pair):
  if not pair:return
  for i in update(mem,q,pair):steps.append([q,i])
 learn(p,ans);choice=pick(net,role,c[0],v,p,ans,mem,cal);q=P(choice['pg'])
 # No useful distinct question: keep the paid result and devote residual budget to deployment instead.
 asked=q!=p and t.left>=2 and (not ans or not ans[1]['y'][2] or mem['held']!=p)
 if asked:
  a=t.take(c,31,());b=t.take(c,31,q)
  if a and b:learn(q,(a,b))
 else:q=p
 held=P(mem['held']);j=0
 while t.left:
  t.take(c,90+j,held);j+=1
 local_loss=[i for qq,i in steps if i<2 and local0.get(qq,[False,False])[i] and mem['claim'].get(qq,[0,0])[i]<=0]
 policy_loss=bool(initial and initial!=held and any(qq==initial and i==2 for qq,i in steps))
 return mem,dict(prekey=start['key'],slot=k,mode=mode,p=p,q=q,asked=asked,held=held,initial=initial,policy_loss=policy_loss,local_loss=local_loss,revocations=steps,log=t.log)
def fold(c,net,cal=None,grade_dev=False):
 mem=mem0();st=begin(c,net,'rfl',mem,cal);recs=[];source=None
 for k in (0,1):
  outcomes={}
  for mode in ('true','sealed','shuffle'):
   m,z=finish(c,net,'rfl',mem,st,k,mode,cal);outcomes[mode]=z
   if mode=='true' and k==0:source=m
  recs.append(outcomes)
 return dict(v=st['v'],pre=st['pre'],prekey=st['key'],pairs=st['pairs'],rows=recs),source
def fork_grade(c,x,t0):
 p=P(x['pre']['pg']);out=[]
 for k,arms in enumerate(x['rows']):
  grades={};cache={}
  for mode,z in arms.items():
   q=P(z['q'])
   if q not in cache:cache[q]=[quad(c,t,p,q) for t in range(t0+4*k,t0+4*k+4)]
   grades[mode]=cache[q]
  out.append(grades)
 return out
def suite(env,r,net,cal):
 c=scen(env,r,0,0);x,mem=fold(c,net,cal);switch=[]
 for shift in (0,1):
  d=scen(env,r,1,shift);st=begin(d,net,'rfl',mem,cal);_,row=finish(d,net,'rfl',mem,st,cal=cal);switch.append(dict(v=st['v'],pre=st['pre'],pairs=st['pairs'],row=row))
 return dict(root=r,fold=x,transfer=switch)
def learnstream(env,r,nets,cal):
 arms=[]
 for role,net in zip(('rfl','ordinary'),nets):
  mem=mem0();bl=[]
  for j in range(8):
   c=scen(env,r,j,int(j>=4));st=begin(c,net,role,mem,cal);mem,row=finish(c,net,role,mem,st,cal=cal);bl.append(dict(v=st['v'],decision=row))
  arms.append(bl)
 return dict(root=r,arms=arms)
def past(c,p,cal0=0):
 return [compact(roll(c,t,p)) for t in range(7000+cal0,7004+cal0)]
def grade_mech(env,x):
 r=x['root'];c=scen(env,r,0,0);f=x['fold'];g=[]
 for j,tr in enumerate(x['transfer']):
  d=scen(env,r,1,j);a=tr['row'];g.append([past(d,P(a[k]),40) for k in ('initial','held')])
 return dict(root=r,forecast=past(c,P(f['pre']['pg'])),chain=fork_grade(c,f,7100),transfer=g)
def grade_speed(env,x):
 r=x['root'];out=[]
 for j in range(8):
  c=scen(env,r,j,int(j>=4));ps=[(),*[P(arm[j]['decision']['held']) for arm in x['arms']]];common={p:past(c,p,60) for p in set(ps)};out.append([common[p] for p in ps])
 return dict(root=r,blocks=out)

