from bridge405 import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import gzip,hashlib,time
def work(args):
 i,root,model,wire=args;from session405 import Learner,act
 c=j(S4/'run1'/'start.json')['cfg'];c['starts']['blind']=24101000000 if wire else 23701000000;c['seed']=405987 if wire else 405899;W,lib,ip,early,late=sameC((c,root),i,None);up=Counter();cost=Counter();L={k:Learner(model,i,k) for k in 'UT'}
 for w in range(1 if wire else 4):
  Z,_,d,vv,uu=W.panel('blind',w,84);cc=Counter(vv);cc.update(uu);up.update(cc);cnt=Counter()
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,c,k,z,b,'blind',w,early[k],late[k],f);rng=np.random.default_rng(c['seed']+w*48679+i*1279+(k=='T'));fix=rng.permutation(np.flatnonzero(z['reach']));n=min(3 if wire else 12,len(fix)//3);R=[];cache={}
    def task(h):
     if h not in cache:
      a=E.start(h);cache[h]=L[k].task(z['x'][h],a['b'],a['g'],a['legal'])
     return cache[h]
    def run(h,t,jj):
     a=task(h);raw=shoot(E,h,t,a.st,a.base.ep,jj);return raw,E.ref(h,t)
    def group(h,t):
     zs=[run(h,t,ii) for ii in range(3)];return [a for a,b in zs],zs[0][1]
    for hh,ex in zip(fix[:n],fix[n:3*n].reshape(n,2)):
     h=int(hh);ex=list(map(int,ex));a=task(h);r0=E.start(h);X=a.st;E.stage='common_ordinary';E.log('common_issue',h,a.first);raw,rf=run(h,-1,a.first);route=a.after_first(rf['bit'],raw);rec=dict(h=h,root=r0['rt'],g=X.g,m=codes(a.base.ep.menu),b=X.b,p=X.p,z=X.z,rule=a.rule,first=a.first,ordinary=[raw['sid'],rf['sid']],eligible=a.offer,extras=ex,route=route)
     if a.offer:
      ee=[task(jj) for jj in ex];dist=[float(np.mean((aa.st.loc-X.loc)**2))+float(aa.st.g!=X.g) for aa in ee];who=int(np.argmin(dist));nb=ex[who];btask=ee[who];rngx=rng.random(2);inds=rng.integers(0,99999,2)
      E.stage='paid_designs_preissued';E.log('issue_all',h,nb,distance:=dist,ex,[a.st.b,a.st.p,a.st.z],[btask.st.b,btask.st.p,btask.st.z]);E.stage='active_and_peer_practice';sa,ra=group(h,0);sb,rb=group(nb,-1);p1=a.read_pair(ra['bit'],sa);Y=a.ob[0];p2=act(Y,X);rawp=[(a,q,ra['bit'],sa[q]) for q in range(3)];rawq=[(btask,q,rb['bit'],sb[q]) for q in range(3)]
      # Same mathematical assimilation rule in both locations, same number of actions and references.
      p3=a.read_fresh(rawp);p4=a.read_fresh(rawq);fee=[];data=[]
      for aa,cc0,ss,xx,idx in zip(ee,ex,rngx,range(2),inds):
       picked=aa.fresh_slot(ss,idx);v,r=run(cc0,-1,picked);fee.append([cc0,picked,v['sid'],r['sid']]);data.append((aa,picked,r['bit'],v))
      p5=a.read_fresh(data);picks=dict(active=p1,follow=p2,same_root_ordinary=p3,other_root_ordinary=p4,two_fresh=p5,first=a.first,base=0,learned_routing=p1 if route=='paired' else p4);E.stage='lock_all';E.log('locked_budget',h,picks);held=[]
      E.stage='independent_future'
      for t in (1,2,3,4):
       ss,rr=group(h,t);held.append([rr['sid'],*[v['sid'] for v in ss]])
      rec.update(near=nb,dist=dist,ng=btask.st.g,nm=codes(btask.base.ep.menu),nb=btask.st.b,np=btask.st.p,nz=btask.st.z,current=[ra['sid'],*[v['sid'] for v in sa]],neighbor=[rb['sid'],*[v['sid'] for v in sb]],two=fee,picks=picks,held=held)
     R.append(rec)
    put(d/(k+'_cases.json'),R);cnt.update(E.ct)
  put(d/'usage.json',dict(native=cnt,up=cc));cost.update(cnt)
 return dict(native=cost,up=up)
def main():
 out,model=[P5/a for a in sys.argv[1:3]];out.mkdir();wire='--wire' in sys.argv;S=[2] if wire else list(range(8));put(out/'start.json',dict(sources=S,method=hashlib.sha256((P5/'BUDGET_MATCH.md').read_bytes()).hexdigest(),model=str(model),train=False,roots_start=24101000000 if wire else 23701000000));t=time.monotonic()
 with ProcessPoolExecutor(len(S)) as ex:D=list(ex.map(work,[(i,out,model,wire) for i in S]))
 put(out/'exit.json',dict(complete=True,usage=D,wall=time.monotonic()-t))
if __name__=='__main__':main()

