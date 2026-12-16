from paths import *
def task(E,L,z,h,parent,rng,md,router):
 r,p=ev.ordinary(E,L,z,h,parent,rng)
 if p is None:return r
 tr,trip=p;dec=decided(md,tr,r['g'],r['opts']);plans=router.plans(dec,r['opts']);qs={k:dec.q if k!='direct3' else dec.qs['direct3'] for k in plans}
 E.stage='pre_issued';E.log('plans_b',h,qs,plans);E.stage='real_probe';obs=trip(0,qs.values());nom={k:int(tab[sym(obs['y'][qs[k]])]) for k,tab in plans.items()}
 E.stage='nomination';E.log('nom_b',h,nom);E.stage='whole_one';a1=trip(1,nom.values());E.stage='whole_two';a2=trip(2,nom.values());keep={k:retained(k,qs[k],a,obs['y'][qs[k]][1],a1['y'][a][1],a2['y'][a][1]) for k,a in nom.items()}
 E.stage='lock';E.log('lock_b',h,keep);E.stage='fresh_visits';future=[trip(t,range(6)) for t in range(3,11)]
 r.update(q=qs,nom=nom,keep=keep,obs=obs,one=a1,two=a2,future=future);return r
def one(args):
 i,out,wire=args;c=read(ev.S4/'run1'/'start.json')['cfg'];c['starts']['blind']=126141000000 if wire else 121141000000;c['seed']=4102327 if wire else 4102917
 W,lib,ip,early,late=ev.sameC((c,out/'capture'),i,None);md=models(i);L={k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:ev.oldmodel(i,k) for k in 'UT'};R=Router(B/'router1'/'route.npz');st=time.monotonic();ns=Counter();cost=Counter();screen=Counter()
 for w in range(1 if wire else 20):
  Z,_,d,up,ux=W.panel('blind',w,84);screen.update(up);screen.update(ux);cc=Counter()
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fh:
   for k in 'UT':
    z=Z[k];b,_=ev.V.public_rule(z,lib[k],ip[k]);E=ev.Board(W,c,k,z,b,'blind',w,early[k],late[k],fh);rng=np.random.default_rng(c['seed']+i*9824513+w*65761+(k=='T')*28123);records=[]
    for hh in rng.permutation(np.flatnonzero(z['reach']))[:4 if wire else 15]:
     r=task(E,L[k],z,int(hh),prev[k],rng,md[k],R);records.append(r);ns.update(ordinary=1,failed=int(r['failed']),eligible=int('q' in r))
    dump(d/(k+'_cases.json'),records);cc.update(E.ct)
  dump(d/'usage.json',dict(native=cc,up=up,aux=ux));cost.update(cc)
 return dict(i=i,n=ns,cost=cost,screen=screen,seconds=time.monotonic()-st)
def main():
 mode,name=sys.argv[1:3];ids=modes(mode);out=B/name;out.mkdir();(out/'capture').mkdir();st=time.monotonic();assert sha(B/'router1'/'route.npz')==read(B/'router1'/'training.json')['weights_sha'];dump(out/'start.json',dict(sources=ids,mode=mode,router=sha(B/'router1'/'route.npz'),sha={n:sha(B/n) for n in ('PROTOCOL.md','router410b.py','run_b.py','paths.py')}))
 with ProcessPoolExecutor(len(ids)) as pool:rr=list(pool.map(one,[(i,out,mode=='wire') for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rr));print([(r['i'],r['n']) for r in rr],flush=True)
if __name__=='__main__':main()

