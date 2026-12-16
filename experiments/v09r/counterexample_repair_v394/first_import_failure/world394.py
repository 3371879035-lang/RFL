from pathlib import Path
import sys,os,time,gzip,json
E=Path(__file__).resolve().parent;OLD=E.parent/'action_scope_v393';sys.path.insert(0,str(OLD))
from ratetest393 import hprior,fit_data
from lab393 import B,Study391,K,np,torch,Lab,init_views,glob,load_f,put,npz,js,arr,write,pub,hashcode,policy_load,filehash
from fact393 import choose,score
from prefix393 import past,enc,eye
from program391 import FIELDS
from hyp394 import apply,later,match,Learner
from collections import Counter,defaultdict
ARMS=('directed','practice')
XN=tuple([t+'_'+s for t in ('t2','t3','t4') for s in FIELDS]+['d34_'+s for s in FIELDS[:9]]+[k+str(a) for k in ('submitted2_','executed2_','submitted3_','executed3_','anchor4_') for a in range(4)]+['goal_is_on_time']+['four_mean_'+str(i) for i in range(4)])
ZN=XN+tuple(['t5_'+s for s in FIELDS]+['d45_'+s for s in FIELDS[:9]]+[k+str(a) for k in ('submitted4_','executed4_') for a in range(4)]+['received_different'])
def zx(x,o4,o5,act,did):
 a,b=enc(o4),enc(o5);return np.r_[x,b,b[:9]-a[:9],eye(act),eye(did),act!=did].astype(np.float32)
def fheads(net,x,past0,base):
 # Four factual terminal forecasts before feedback; reference B and old terminal both marginalised, none available to the actor.
 out=[];s=np.arange(16);b=s//4;y=s%4;z=np.arange(4)
 with torch.no_grad():
  for m,u in zip(net.ms,net.xs(x,past0)):
   q,ma,pa=[o.softmax(-1).numpy() for o in m(u)]
   for mat in (ma[:,b,:,:],np.take_along_axis(pa,np.broadcast_to((y[:,None]^z)[None,:,None,:],pa.shape),3)):
    v0=np.einsum('ns,nsak->nak',q,mat);v0[np.arange(len(q)),base]=q.reshape(len(q),4,4).sum(1);out.append(v0)
 return np.stack(out,2)
class World:
 def __init__(self,i,c,r):
  self.i=i;self.c=c;B.setup_cpu();torch.set_num_threads(1);self.st=Study391(i,c,r);self.d=self.st.d;self.md=glob(i);self.f={k:load_f(i,k) for k in K};self.nets={k:hprior(k,OLD/'fact1'/str(i),fit_data(i,k)[0]) for k in K}
 def panel(self,ph,j,count):
  sites,state,up=self.st.s.public_sites(ph,j);d=self.d/f'{j:03}_{ph}';rng=np.random.default_rng(self.c['lottery']+2071*self.i+j*101+{'practice':0,'trial':30017,'blind':71849}[ph]);Q={};pack={};met={}
  with gzip.open(d/'previews.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
   lab=Lab(self.st,log)
   for k in K:
    ix=rng.permutation(len(sites[k]['ids']))[:count] if count is not None else np.arange(len(sites[k]['ids']));z=init_views(self.st,k,sites,ix,self.md[k],self.f[k]);n=len(ix);ii=np.arange(n);p=z['p0'];ss=lab.scout(z,self.f[k],self.md[k],[(int(v),) for v in p]);reach=ss['reach'][ii,p];b=np.maximum(0,ss['base'][ii,p]);menu=ss['menu'][ii,p];hp=np.stack([past(o,s,e) for o,s,e in zip(z['O'],z['Q'],z['A'])]);xx=ss['xx'][ii,p];e,d4=self.nets[k].predict(xx,hp,z['g'],b);prob=fheads(self.nets[k],xx,hp,b);base=choose(d4.mean(2),menu,b);legal=~menu.copy();legal[ii,b]=True;cons=np.all(np.stack([choose(d4[:,:,h],menu,b) for h in range(4)])==base,axis=0);O4=[];q3=[];e3=[]
    for h in ii:
     key=tuple(z['ky'][h])+(int(z['ab'][h,p[h]]),);o,s,a=lab.pre[key];O4.append(o[-1] if reach[h] else o[-1]);q3.append(s[3]);e3.append(a[3])
    o4=np.asarray(O4);o3=z['O'][:,3];xp=np.c_[enc(z['O'][:,2]),enc(o3),enc(o4),enc(o4)[:,:9]-enc(o3)[:,:9],eye(z['Q'][:,2]),eye(z['A'][:,2]),eye(q3),eye(e3),eye(base),z['g']==1,d4.mean(2)].astype(np.float32);assert xp.shape[1]==len(XN);sig=np.c_[enc(o4)[:,:9]/np.array([8,8,8,10,10,12,14,1,1]),eye(base),z['g']==1,d4.mean(2)].astype(np.float32)
    z.update(x=xp,sig=sig,reach=reach,b=b,base=base,legal=legal,cons=cons,o4=o4,q3=np.array(q3),e3=np.array(e3),heads=prob,d4=d4);Q[k]=z
    for nm in ('ids','g','p0','ab','ky','O','Q','A','x','sig','reach','base','b','legal','cons','o4','q3','e3','heads','d4'):pack[k+'_'+nm]=z[nm]
   met=dict(lab.cost)
  npz(d/'public_before.npz',**pack);return Q,state,d,dict(up),met
class Native:
 def __init__(self,w,fh):self.w=w;self.log=fh;self.n=0;self.steps=0
 def run(self,k,z,h,mode,tag,rules=None,weights=None,uv=None,cut=None):
  ky=tuple(map(int,z['ky'][h]));root=ky[0];ep=B.p.Port(*self.w.st.s.native_args(root),when=-1,move=None);p=int(0 if mode=='reference' else z['p0'][h]);x=z['x'][h];b=int(z['base'][h]);legal=z['legal'][h];sel=None;u=-1;vv=-1;self.n+=1;sid=self.n;sub=[];exe=[]
  def ob():v,no=ep.public();return [*v,int(no)]
  def send(t,a,o):
   a=int(o[9] if a<0 else a);ep.when=t;ep.move=None if a==o[9] else a;ep.step();rc=ep.receipt;assert rc['submitted']==a and rc['executed']==ep.trace[-1].at.action;sub.append(a);exe.append(int(rc['executed']))
  for t,a in enumerate(ky[1:]):o=ob();assert o==z['O'][h,t].tolist();send(t,a,o)
  o=ob();assert o==z['O'][h,3].tolist() and sub==z['Q'][h].tolist() and exe==z['A'][h].tolist();send(3,int(z['ab'][h,p]),o);req4=-1;req5=-1;nom5=-1;late_x=None;rule_gen=-1
  if ep.live:
   o4=ob()
   if mode=='reference':u=o4[9]
   else:
    assert z['reach'][h] and o4==z['o4'][h].tolist() and sub[3]==z['q3'][h] and exe[3]==z['e3'][h]
    if mode=='literal':u=b if uv[0]<0 else int(uv[0])
    elif mode=='weights':
     s=(z['d4'][h]*np.asarray(weights)).sum(1);u=int(choose(s[None],(~(legal&(np.arange(4)!=z['b'][h])))[None],np.array([z['b'][h]]))[0])
    elif mode=='inherited':u=int(z['b'][h])
    else:
     u,sel=apply(rules if rules is not None else [],x,b,legal);rule_gen=sel['generation'] if sel else -1
     if cut=='late_only':u=b
    assert legal[u]
   req4=int(u);write(self.log,['send4',sid,k,h,root,tag,p,req4,rule_gen]);send(4,req4,o4)
   if ep.live:
    o5=ob();nom5=o5[9];late_x=zx(x,o4,o5,req4,exe[4])
    if mode=='literal':vv=nom5 if uv[1]<0 else uv[1]
    else:vv=later(sel,late_x,nom5) if cut!='early_only' else nom5
    req5=int(vv);write(self.log,['send5',sid,req4,exe[4],o5,req5]);send(5,req5,o5)
  elif mode!='reference':assert not z['reach'][h]
  ep=ep.finish();tr=pub(ep);bits=int(ep.result);L=len(tr);self.steps+=L;write(self.log,['finished',sid,k,h,root,tag,p,bits,tr,sub,exe]);return dict(id=sid,bit=bits,steps=L,req4=req4,req5=req5,nom5=nom5,rule=rule_gen),late_x

