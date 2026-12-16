from pathlib import Path
import sys
P=Path(__file__).resolve().parent;V=P.parent/'discriminating_trials_v415';sys.path.insert(0,str(V))
from shared415 import *
from actor415 import InquiryNet,pairchoice
from features414 import DU
def setup416(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];ex=5000000000 if wire else 0;c['starts'].update(practice=261141600000+ex,blind=262141600000+ex);c['seed']=41607391 if wire else 41610039
 S,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,_=front(i)
 return c,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def rng(i,k,w,wire,blind=False,salt=0):return np.random.default_rng(41639157+i*25971097+(k=='T')*14549+w*175013+wire*129607+blind*4791137+salt)
def base_net():
 f=V/'fit1'/'short.npz';assert sha(f)==read(V/'fit1'/'short.json')['sha'];return InquiryNet(f)
class PublicBoard(Board):
 def log(self,tag,*args):
  super().log(tag,*args)
  if tag=='whole':self.visible[args[0]]=args[7]
def local(base,changed,hits):
 # Compare observations in the next three physically visible common steps after the first issued change.
 if not hits:return [0.]*17
 t=min(hits)+1;end=min(t+3,len(base),len(changed))
 if end<=t:return [0.]*17
 x=np.array([np.asarray(changed[ii][0][1:9],float)-np.asarray(base[ii][0][1:9],float) for ii in range(t,end)])
 return np.r_[np.tanh(x.mean(0)/3),np.tanh(abs(x).mean(0)/3),len(x)/3].tolist()
def trip(j,t,menu):
 z=j.tour(t,menu);b=j.E.visible[z['ids'][0]];z['loc']={jj:local(b,j.E.visible[sid],z['fire'][jj]) for jj,sid in z['ids'][2].items()};return z
def prim(E,L,z,hh,old,rg,md,N):
 r,pk=ordinary(E,L,z,int(hh),old,rg)
 if pk is None:return r,None
 j=Job(E,r,pk,md);q=j.q;h=r['h'];E.stage='issue_first';E.log('first414',h,q);E.stage='first';one=trip(j,0,[q]);oq=one['y'][q];ctx,x=encode(j.tr,r['g'],j.opts,j.ps);f=N.propose(ctx,x,q,symbol(oq));f={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in f.items()};a=f['a'];E.stage='issue_second';E.log('nominate414',h,f);E.stage='second';two=trip(j,1,[a]);b=f['route'][symbol(two['y'][a])];E.stage='issue_third';E.log('respond414',h,b);E.stage='third';three=trip(j,2,[b]);keep=int(samekeep(q,oq[1],a,two['y'][a][1],b,three['y'][b][1]));E.stage='base_lock';E.log('lock414',h,keep)
 r.update(q=q,a=a,b=b,f=f,base=keep,one=one,two=two,three=three);return r,j
def make_board(S,c,k,z,lib,ip,e,l,phase,w,out):
 ref,_=ev.V.public_rule(z,lib[k],ip[k]);return PublicBoard(S,c,k,z,ref,phase,w,e[k],l[k],out)

