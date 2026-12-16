from env409 import *
from inquiry409 import Bank,Teacher
from leave408 import empirical
from collections import defaultdict
def legacy(pp,v,q,o):
 w=pp[q,:,o[0]];w=w/w.sum();s=v@np.array([w[0],1.-w[0]]);s[q]=(s[q]+o[1])*.5;return int(s.argmax())
def oldq(p):
 m=p.mean(axis=1,keepdims=True);return int(np.argmax((p*np.log(p/m)).sum(axis=(1,2))))
def observation_promise(sc,q):
 top=sc.v.argmax(1);first=int(np.argmax(sc.w));oppo=[h for h in np.argsort(-sc.w,kind='stable') if top[h]!=top[first]]
 ids=[first]+([int(oppo[0])] if oppo else [])
 return [[int(sc.ids[h]),float(sc.w[h]),int(top[h]),int(np.argmax(sc.p[h,q])),float(np.max(sc.p[h,q]))] for h in ids]
def episode(E,L,z,h,op,rng,oldW,bank,teach,mean,ph):
 r,bundle=ordinary(E,L,z,h,op,rng)
 if bundle is None:return r,None
 tr,trip=bundle;g=r['g'];opts=r['opts'];sc=bank.from_public(tr,g,opts);rq=int(rng.integers(6));qs=sc.proposals(teach.w,rq)
 parent=op.begin_failure(oldW,tr,g,opts[:4]);pp,v=model(oldW,design(tr,g,opts));qs.update(legacy4=parent.q,legacy6=oldq(pp),parent_constant=parent.q)
 E.stage='promise';promise=dict(q=qs,prior=sc.prior,rawQ=sc.qval,info=sc.info,learned=sc.qval+(sc.f@teach.w if teach.w is not None else 0.),
           pred=sc.forecast(qs['learned']),hyp=observation_promise(sc,qs['learned']),digest=sc.digest(),direct=sc.direct,coin=rq)
 E.log('predict_before_trial',h,promise);r['promise']=promise
 # Six independent shadow choices q=0..5 were fixed before the first tape. No actor gets the five other receipts.
 E.stage='diagnose';probe=trip(0,range(6));allnom=[];posts=[]
 for q in range(6):
  a,w=sc.update(q,probe['y'][q]);allnom.append(a);posts.append(w)
 nom={k:allnom[q] for k,q in qs.items()};nom['mask_receipt']=nom['direct_repeat']=sc.direct
 nom['legacy4']=legacy(pp[:4],v[:4],qs['legacy4'],probe['y'][qs['legacy4']]);nom['legacy6']=legacy(pp,v,qs['legacy6'],probe['y'][qs['legacy6']])
 nom['parent_constant']=parent.after_diagnostic(probe['y'][parent.q])
 E.stage='nominate';E.log('nominate_after_probe',h,nom,allnom);E.stage='confirmation1';one=trip(1,allnom+list(nom.values()))
 sec=dict(nom);a=nom['parent_constant'];sec['parent_constant']=parent.after_first_whole(one['y'][a])
 E.stage='second';E.log('choose_last',h,sec,allnom);E.stage='confirmation2';two=trip(2,allnom+list(sec.values()))
 keep={k:(a if one['y'][a][1]+two['y'][a][1]>0 else -1) for k,a in nom.items() if k!='parent_constant'}
 a=nom['direct_repeat'];keep['direct_repeat']=a if probe['y'][a][1]+one['y'][a][1]+two['y'][a][1]>0 else -1
 a,b=nom['parent_constant'],sec['parent_constant'];m=parent.after_second_whole(two['y'][b]);e=empirical(a,one['y'][a][1],b,two['y'][b][1]);keep['parent_constant']=m if mean>0 else e
 branch=[a if one['y'][a][1]+two['y'][a][1]>0 else -1 for a in allnom]
 E.stage='lock';E.log('fixed_before_future',h,keep,branch);E.stage='fresh_revisit';future=[trip(t,range(6)) for t in range(3,7 if ph=='trial' else 11)]
 Y=np.mean([[f['y'][t][1] for t in range(6)] for f in future],axis=0);credit=np.array([float(Y[a]) if a>=0 else 0. for a in branch])
 r.update(probe=probe,nom=nom,allnom=allnom,one=one,sec=sec,two=two,keep=keep,branch=branch,future=future,credit=credit,post_shift=.5*abs(posts[qs['learned']]-sc.w).sum())
 return r,(sc.f,credit,sc.qval)
def worker(args):
 i,out,src,wire=args;md=out/'models'/str(i);md.mkdir();cfg,W,lib,ip,early,late=setup(i,out,wire);L={k:Learner(V5/'feedback_v405',i,k) for k in 'UT'};prev={k:oldmodel(i,k) for k in 'UT'};banks={};gmean={};origin={};teachers={k:Teacher() for k in 'UT'}
 for k in 'UT':
  f=src/'models'/str(i)/(k+'.npz');banks[k]=Bank.load(f);g0=V8/'leave_decision'/'trial1'/'models'/str(i)/(k+'.npz')
  with np.load(g0,allow_pickle=False) as a:gmean[k]=float(a['mean'])
  origin[k]=dict(history=sha(f),old=sha(V8/'feedback408'/f'{i}_{k}.npz'),oldgate=sha(g0),old_mean=gmean[k])
 put(md/'inputs.json',origin);tot={};natives={};screen={};secs={};ticks={}
 for ph in ('trial','blind'):
  w=0;start=time.monotonic();cnt=Counter();ct=Counter();upm=Counter()
  while True:
   Z,_,d,up,aux=W.panel(ph,w,84);upm.update(up);upm.update(aux);cc=Counter();cards={}
   with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    for k in 'UT':
     rng=genrng(i,k,ph,w,wire);roots=rng.choice(prev[k].history,16,replace=False);oldW=prev[k].prepare(roots);cards[k]=roots
     z=Z[k];be,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,cfg,k,z,be,ph,w,early[k],late[k],f);items=[];batch=[]
     for h in rng.permutation(np.flatnonzero(z['reach']))[:5 if wire else 15 if ph=='blind' else 10]:
      r,val=episode(E,L[k],z,int(h),prev[k],rng,oldW,banks[k],teachers[k],gmean[k],ph);items.append(r);cnt.update(ordinary=1,failed=int(r['failed']),eligible=int(val is not None))
      if val is not None:batch.append(val)
     put(d/(k+'_cases.json'),items);cc.update(E.ct)
     if ph=='trial':teachers[k].add(batch)
   put(d/'cards.json',cards);put(d/'usage.json',dict(native=cc,up=up,aux=aux));ct.update(cc);w+=1;dt=time.monotonic()-start
   if wire and w>=2 or not wire and (ph=='blind' and w>=12 or ph=='trial' and (dt>=600 or w>=500)):break
  tot[ph]=dict(cnt);natives[ph]=ct;screen[ph]=upm;secs[ph]=dt;ticks[ph]=w
  if ph=='trial':
   for k,th in teachers.items():
    with (md/(k+'_teacher.npz')).open('xb') as f:np.savez_compressed(f,w=th.w,A=th.A,b=th.b,n=th.n)
   put(md/'teacher_frozen.json',dict(n={k:th.n for k,th in teachers.items()},seconds=dt,waves=w))
 rr=dict(i=i,counts=tot,native=natives,screen=screen,seconds=secs,waves=ticks);put(md/'exit.json',rr);return rr
def main():
 mode,source,name=sys.argv[1:4];assert mode in ('wire','formal');wire=mode=='wire';src=P/source;assert j(src/'exit.json')['complete'] and j(src/'start.json')['mode']==mode;out=openout(name);ids=j(src/'start.json')['sources'];start=time.monotonic()
 fs=[P/n for n in ('PROTOCOL.md','history409.py','env409.py','inquiry409.py','run409.py')];put(out/'start.json',dict(mode=mode,A=source,sources=ids,sha={f.name:sha(f) for f in fs}))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,out,src,wire) for i in ids]))
 put(out/'exit.json',dict(complete=True,wall=time.monotonic()-start,workers=rr));print([(r['i'],r['counts']) for r in rr],flush=True)
if __name__=='__main__':main()

