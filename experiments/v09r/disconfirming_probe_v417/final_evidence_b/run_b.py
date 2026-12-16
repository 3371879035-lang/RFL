from pathlib import Path
import sys
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B.parent))
from exam417 import *
from planner417 import query
from reader417b import embed,before,Reader,choose
AR=('empirical','hidden','read')
def setup_b(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];c['starts']['blind']=352141700000+5000000000*wire;c['seed']=4717911 if wire else 4717037;S,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,_=front(i);return c,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def rg_b(i,k,w,wire):return np.random.default_rng(41719779+i*25873133+w*126073+wire*95491+(k=='T')*17939)
def issue(r,cx,x,ps,net):
 root,px,c=pack(r,cx,x,ps);m=menu(r);a=query(*net.distributions(root,px),m);return root,px,c,m,a
def decisions(net,head,r,root,px,stats,m,ask,d,conf,j):
 p=ask['probe'];target=targets(r);first=rec(d,p);v=rec(conf,target[j]);E=entry(d,p,'event');inc=int(r['base']>=0);ps=m.index(p);bb,cc=before(embed(net,root,px),stats,inc,ps,ask,E,int(first[1]),j);vh=head.value(bb,cc);vr=head.value(bb,cc,v[1]);ao=settled(dict(targets=target,stats=stats,inc=inc),ask,dict(y=first),j,dict(y=v));ret={'empirical':ao,'hidden':choose(vh,j,inc),'read':choose(vr,j,inc)};return {a:(target[s] if s>=0 else -1) for a,s in ret.items()},vh.tolist(),vr.tolist()
def worker(arg):
 i,out,wire=arg;c,S,lib,ip,e,l,md,L,old=setup_b(i,out,wire);net=ProbeNet(weights(False));head=Reader(B/'fit1'/'head.npz');N=base_net();ct=Counter();pc=Counter()
 for w in range(1 if wire else 12):
  Z,_,dp,aa,bb=S.panel('blind',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];E=make_board(S,c,k,z,lib,ip,e,l,'blind',w,f);rg=rg_b(i,k,w,wire);rows=[];jobs=[]
    for h in rg.permutation(np.flatnonzero(z['reach']))[:(8 if wire else 24)]:
     h=int(h);r,job=prim(E,L[k],z,h,old[k],rg,md[k],N);rows.append(r);ct.update(ordinary=1,failed=r['failed'])
     if job is None:continue
     ct.update(eligible=1,supported=r['base']>=0,tickets_per_arm=2);cx,x=encode(job.tr,r['g'],job.opts,job.ps);root,px,stats,m,ask=issue(r,cx,x,job.ps,net);p=ask['probe'];E.stage='issue_probe_b';E.log('probe_b',h,ask);E.stage='probe_b';d=actual(job,3,[p]);evv=entry(d,p,'event');j=ask['route'][evv[ask['channel']]];E.stage='issue_confirm_b';E.log('confirm_b',h,j)
     # Masked final choice is computable and sealed BEFORE taking ordinary confirmation, but every arm still pays the same full trial.
     inc=int(r['base']>=0);tar=targets(r);basef,mod=before(embed(net,root,px),stats,inc,m.index(p),ask,evv,rec(d,p)[1],j);v0=head.value(basef,mod);hid=choose(v0,j,inc);E.log('prelocked_b',h,tar[hid] if hid>=0 else -1,v0.tolist())
     E.stage='confirm_b';cf=actual(job,4,[tar[j]]);ret,vh,vr=decisions(net,head,r,root,px,stats,m,ask,d,cf,j);assert vh==v0.tolist() and ret['hidden']==(tar[hid] if hid>=0 else -1)
     E.stage='lock_b';E.log('lock_b',h,ret,vr);r.update(probe_b=ask,d=d,nom=j,cf=cf,locks=ret,vh=vh,vr=vr);jobs.append((r,job))
    E.stage='seal_b';E.log('seal_b',w,[[r['h'],r['locks']] for r,_ in jobs])
    E.stage='held_b'
    for r,j in jobs:r['holds']=[actual(j,t,targets(r)) for t in range(8,24)]
    dump(dp/(k+'_rows.json'),rows);pc.update(E.ct)
  dump(dp/'setup.json',dict(ordinary=aa,aux=bb))
 return dict(i=i,counts=ct,physical=pc)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=B/('wire' if wire else 'exam1');ids=[0] if wire else list(range(8));m=read(B/'fit1'/'exit.json');assert m['complete'] and sha(B/'fit1'/'head.npz')==m['sha']
 if not wire:assert read(B/'wire'/'audit.json')['complete']
 begin(out);st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,head=m['sha'],inquiry=sha(weights(False)),hash={n:sha(B/n) for n in ('PROTOCOL.md','reader417b.py','train_b.py','run_b.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rs));print([x['counts'] for x in rs])

