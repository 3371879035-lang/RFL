from pathlib import Path
import sys
P19=Path(__file__).resolve().parent;V18=P19.parent/'value_of_retesting_v418';sys.path.insert(0,str(V18))
from source418 import *
from exam418 import actor as oldactor,oldcard
from actor418 import sym,DU,views,value_features
def world19(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];d=5000000000*wire;c['starts'].update(practice=461141900000+d,blind=462141900000+d);c['seed']=41929837 if not wire else 41980963
 S,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,_=front(i)
 return c,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def rg19(i,k,wi,wire,blind):return np.random.default_rng(4198763+i*2731847+(k=='T')*17239+wi*133723+wire*916133+blind*3133937)
def panels19(st,w,phase):
 _,S,*_=st;panels=[]
 for wi in (2*w,2*w+1):
  Z,_,dp,a,b=S.panel(phase,wi,84);panels.append(Z);dump(dp/'setup.json',dict(ordinary=a,aux=b))
 return panels
def token(z,p):return int(sym(np.r_[rec(z,p),entry(z,p,'event')[:8]]))
def common19(st,panels,k,i,w,wire,phase,f,N,M):
 c,S,lib,ip,e,l,md,L,old=st;rows={};cards={};boards=[];cnt=Counter();blind=phase=='blind'
 for half,z0 in enumerate(panels):
  wi=2*w+half;z=z0[k];E=make_board(S,c,k,z,lib,ip,e,l,phase,wi,Lane(f,wi));boards.append(E);rg=rg19(i,k,wi,wire,blind)
  for hh in rg.permutation(np.flatnonzero(z['reach']))[:(6 if wire else 32)]:
   h=int(hh);u=f'{wi}:{h}';r,j=prim(E,L[k],z,h,old[k],rg,md[k],N);rows[u]=r;cnt.update(ordinary=1,failed=r['failed']);obs_marker(f,'arrive19',u)
   if j is None:continue
   cx,x=encode(j.tr,r['g'],j.opts,j.ps);root,px,stats=pack(r,cx,x,j.ps);tar=targets(r);inc=int(r['base']>=0);bu=M.prepare(root,px,stats,inc);v0=M.view(bu,inc,[]);s=int(v0['bid'][0].argmax());obs_marker(f,'first19',u,s,tar[s],v0['bid'][0].tolist())
   E.stage='common19';q=actual(j,3,[tar[s]]);o=token(q,tar[s]);v=M.view(bu,inc,[(s,o)]);bid=v['bid'][0].tolist();r.update(common19=q,side19=s,obs19=o,bid19=bid,stop19=int(v['old'][0]));obs_marker(f,'state19',u,o,bid,r['stop19'])
   cards[u]=dict(job=j,inc=inc,tar=tar,s=s,o=o,bids=bid,bu=bu,v0=v0,v=v,root=root,px=px[:2],stats=stats,old=None if inc else oldcard(u,0,r,cx,x,j.ps));cnt.update(eligible=1,supported=inc,opened=1-inc)
 gr={}
 for inc in (0,1):
  us=[u for u,d in cards.items() if d['inc']==inc];ss=sorted((u for u in us if max(cards[u]['bids'])>0),key=lambda u:-max(cards[u]['bids']))[:len(us)//4];gr[str(inc)]=ss;cnt['funded'+str(inc)]+=len(ss)
 obs_marker(f,'fund19',gr);return rows,cards,boards,cnt,gr

