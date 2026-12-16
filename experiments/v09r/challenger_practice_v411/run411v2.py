from infra411 import *
from policy411 import weights,propose,MATCH,ROLES,gate408
from commit411 import promised
LIVE_ROLES=ROLES+('advance',)
def legacy_model(i,k):
 f=ev.V8/'leave_decision'/'trial1'/'models'/str(i)/(k+'.npz')
 with np.load(f,allow_pickle=False) as z:return float(z['mean'])
def episode(E,L,z,h,parent,rng,md,oldw,mean,W):
 r,pack=ev.ordinary(E,L,z,h,parent,rng)
 if pack is None:return r
 tr,trip=pack;ct=Context(tr,r['g'],r['opts'],*md);q=ct.q;d=ct.direct
 leg=parent.begin_failure(oldw,tr,r['g'],r['opts'][:4]);qs={n:q if n not in ('legacy408','direct3') else int(leg.q) if n=='legacy408' else d for n in LIVE_ROLES}
 perm=list(map(int,rng.permutation(6)));E.stage='inquiry';E.log('q411',h,qs,perm);E.stage='probe';first=trip(0,qs.values());o=first['y'][q];s,c=ct.first(o)
 advance,prescore,pp=promised(ct,o,md[0].p,md[4],W['full']);nom={n:s for n in MATCH+('advance',)};nom.update(direct3=d,old_cross=c,legacy408=leg.after_diagnostic(first['y'][leg.q]));E.stage='incumbent';E.log('s411',h,nom,advance,prescore,pp);E.stage='try_incumbent';second=trip(1,nom.values());y=second['y'][s];case=Question(ct,o,y);last=propose(case,W,o,y,perm);last.update(advance=advance,direct3=d,old_cross=c,legacy408=leg.after_first_whole(second['y'][leg.a]))
 b=last['full'];fc=case.promise(b);E.stage='proposal';E.log('b411',h,last,case.score(W['full'],'full'),fc)
 E.stage='third_live';third=trip(2,last.values());keep={n:samekeep(qs[n],first['y'][qs[n]][1],nom[n],second['y'][nom[n]][1],a,third['y'][a][1]) for n,a in last.items() if n!='legacy408'}
 keep['legacy408']=gate408(leg,third['y'][last['legacy408']],mean);post=case.post(b,third['y'][b]);E.stage='lock';E.log('k411',h,keep,post);E.stage='fresh_visits';future=[trip(t,range(6)) for t in range(3,11)]
 r.update(q=qs,s=nom,c=c,b=last,advance=advance,first_test=first,second_test=second,third=third,keep=keep,future=future,perm=perm,forecast=fc,post=post);return r
def worker(args):
 i,out,src,wire=args;cfg,W,lib,ip,early,late=world(i,out,wire);m=weights(src/'freeze.npz');md={k:source(i,k) for k in 'UT'};L={k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:ev.oldmodel(i,k) for k in 'UT'};mean={k:legacy_model(i,k) for k in 'UT'};ns=Counter();native=Counter();ups=Counter();st=time.monotonic()
 for w in range(2 if wire else 24):
  Z,_,d,up,ux=W.panel('blind',w+2 if wire else w,84);cc=Counter();ups.update(up);ups.update(ux);cards={}
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];ref,_=ev.V.public_rule(z,lib[k],ip[k]);E=ev.Board(W,cfg,k,z,ref,'blind',w+2 if wire else w,early[k],late[k],f);rng=rng_for(i,k,'blind',w+2 if wire else w,wire);rr=np.random.default_rng(41138293+(k=='T')*253507+w*66107+i*409319+int(wire));cards[k]=rr.choice(prev[k].history,16,replace=False);oldW=prev[k].prepare(cards[k]);items=[]
    for hh in rng.permutation(np.flatnonzero(z['reach']))[:4 if wire else 15]:
     r=episode(E,L[k],z,int(hh),prev[k],rng,md[k],oldW,mean[k],m);items.append(r);ns.update(ordinary=1,fail=int(r['failed']),eligible=int('q' in r))
    dump(d/(k+'_cases.json'),items);cc.update(E.ct)
  dump(d/'cards.json',cards);dump(d/'usage.json',dict(native=cc,up=up,aux=ux));native.update(cc)
 return dict(i=i,n=ns,cost=native,screen=ups,seconds=time.monotonic()-st)
def main():
 mode,train,name=sys.argv[1:4];ids=modes(mode);src=P/train;assert read(src/'start.json')['mode']==mode and sha(src/'freeze.npz')==read(src/'exit.json')['frozen'];out=prep(name);st=time.monotonic()
 dump(out/'start.json',dict(mode=mode,sources=ids,train=train,frozen=sha(src/'freeze.npz'),sha={s:sha(P/s) for s in ('MODEL.md','PROTOCOL.md','decision411.py','policy411.py','run411v2.py','commit411.py','PRECOMMIT.md','infra411.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rows=list(ex.map(worker,[(i,out,src,mode=='wire') for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rows));print([(r['i'],r['n']) for r in rows])
if __name__=='__main__':main()


