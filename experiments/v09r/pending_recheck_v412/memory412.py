"""Source-agnostic pending-memory and ticket allocator. NumPy only. No evaluator, simulation or source identifiers."""
import numpy as np
from decision411 import samekeep
E4=np.eye(4);ALL=('full','v411','random','pre','recipient_only','unlinked','similar')
def fingerprint(base,edited,opt,obs):
 # Only the publicly visible post-edit states and actions. A padded unobserved step is indicated separately.
 t=opt[0];c,u,g=obs
 def part(path):
  future=path[t+1:t+4];arr=np.zeros((3,8))
  if future:arr[:len(future)]=[np.tanh(np.asarray(v[0][1:9],float)/4) for v in future]
  return arr,np.array([int(v[2]) for v in path[t:t+3]]),len(future)
 a,aa,na=part(base);b,bb,nb=part(edited);delta=b-a;nn=min(len(aa),len(bb))
 return np.r_[E4[int(c)],u,g,delta.mean(0),np.abs(delta).mean(0),(nb-na)/3,(len(edited)-len(base))/16,(np.sum(aa[:nn]!=bb[:nn])+abs(len(aa)-len(bb)))/3]
def pack_public(ct,sc,b0,o,y):
 return dict(g=int(ct.g),opts=ct.opts,x=ct.x[:,:45],prior=ct.v,score=sc,q=int(ct.q),s=int(ct.first(o)[0]),b0=int(b0),o=np.asarray(o),y=np.asarray(y))
def keep2(h):return h['s'] if h['y'][1]+int(h['s']==h['q'])*h['o'][1]>0 else -1
def keep3(h,j,v):return samekeep(h['q'],h['o'][1],h['s'],h['y'][1],j,v[1])
def local(h,j):
 x=h['x'][j];q,s,b=h['q'],h['s'],h['b0'];o,y=h['o'],h['y']
 return np.r_[x[:13],x[29:45],j==q,j==s,j==b,8*h['prior'][j],8*h['score'][j],8*h['score'][b],E4[int(o[0])],o[1:],E4[int(y[0])],y[1:],x[2:4]*y[1],8*h['score'][j]*y[1]]
def pending(h,oldb,lock,seq,observed):
 # observed: (which whole edit, public trial receipt, fingerprint) for the three actual questions.
 if lock!=-1:return []
 out=[]
 for j in dict.fromkeys([h['s'],int(oldb)]):
  ps=[fp for a,y,fp in observed if a==j and y is not None]
  if not ps or any(y[1]!=0 for a,y,fp in observed if a==j):continue
  f=np.mean(ps,0);key=np.asarray(h['opts'][j]);a=local(h,j);out.append(dict(seq=seq,j=int(j),opt=key,local=a,fp=f,x=h['x'][j],donor=np.r_[a,len(ps)/3,f]))
 return out
def links(records,h):
 opts=h['opts'];ls=[]
 for d in records:
  t,src,dst=d['opt'];js=np.flatnonzero((opts[:,1]==src)&(opts[:,2]==dst))
  if not len(js):continue
  # Prefer an exact program when present; otherwise align to a public, analogous decision.
  sl=h['x'][js,29:37]-d['x'][29:37];dx=(np.abs(opts[js,0]-t)/12+np.mean(sl*sl,axis=1));ex=np.flatnonzero(opts[js,0]==t);j=int(js[ex[0] if len(ex) else dx.argmin()]);z=h['x'][j,29:37];old=d['x'][29:37];f=d['fp'];dist=float(abs(opts[j,0]-t)/12+np.mean((z-old)**2));a=local(h,j)
  rel=np.r_[1.,int(opts[j,0]==t),(opts[j,0]-t)/12,dist,z-old,np.abs(z-old),(z-old)*f[6:14],np.mean(np.abs(f[6:14])),h['g']!=1,d['x'][1]==(h['g']!=1)]
  pair=np.r_[d['donor'],a[29:],rel,a[-4:]*f[3],rel[1]*f[6:14]]
  ls.append(dict(mem=d,j=j,rel=rel,pair=pair,dist=dist))
 return ls
def after_features(link,fp):
 a=link['mem']['fp'];r=link['rel'];return np.r_[link['pair'],fp,fp[6:14]-a[6:14],fp[6:14]*a[6:14],np.abs(fp[6:14]-a[6:14]),r[:4]*fp[4],a[:4]*fp[4],r[:4]*fp[3]]
def choose(h,ls,W,perm):
 b0=h['b0'];li=local(h,b0);ref=float(li@W['local'][:,0]);plans=[];cost=float(W['cost'])
 for l in ls:
  d=l['mem'];j=l['j'];base=float(local(h,j)@W['local'][:,0]-ref);dv=d['donor']@W['old'];p=l['pair'];delta=p@W['pair']
  raw=base+float(delta[0]) if j!=b0 else 0.;pre=dv+p@W['pre'];plans.append(dict(receiver=raw,direct=base,old=dv,pre=pre,score=raw+max(0.,float(pre[0])-cost),ind=base+max(0.,float(dv[0])-cost),recv_pos=float(np.clip(delta[1],0,1)),recv_only=float(np.clip(delta[2],0,1))))
 def pick(key):
  if not plans:return -1
  i=max(range(len(plans)),key=lambda j:plans[j][key]);return i if plans[i][key]>0 else -1
 a=pick('score');idx={'full':a,'pre':a,'recipient_only':a,'v411':-1,'unlinked':pick('ind'),'random':int(perm[0]) if a>=0 else -1,'similar':min(range(len(ls)),key=lambda j:ls[j]['dist']) if ls else -1}
 return idx,plans
def funding(h,ls,idx,plans,byfp,W):
 cost=float(local(h,h['b0'])@W['local'][:,0]);use={};fc={}
 for n in ('full','pre','unlinked','similar','v411','recipient_only'):
  i=idx[n];use[n]=False
  if i<0:continue
  l=ls[i];p=plans[i];fp=byfp[l['j']]
  if n=='full' or n=='pre':
   v=p['old']+after_features(l,fp)@W['post'];v0=p['pre'];fc[n]=[float(v0[0]),float(v[0]),float(np.clip(v0[1],0,1)),float(np.clip(v[1],0,1))];use[n]=float(v[0] if n=='full' else v0[0])>cost
  elif n=='unlinked':use[n]=p['old'][0]>cost
  elif n=='similar':use[n]=fp[4]>0
 use['random']=bool(use['full']);return {k:bool(x) for k,x in use.items()},cost,fc
