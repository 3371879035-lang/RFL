from infra410 import *
def collect(args):
 i,out,wire=args;cfg,W,lib,ip,early,late=world(i,out/'capture',wire)
 L={k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'};parent={k:ev.oldmodel(i,k) for k in 'UT'};models={k:previous(i,k) for k in 'UT'}
 ns=Counter();cost=Counter();screen=Counter();start=time.monotonic()
 for w in range(1 if wire else 24):
  Z,_,d,up,aux=W.panel('practice',w,84);screen.update(up);screen.update(aux);cc=Counter()
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fh:
   for k in 'UT':
    z=Z[k];b,_=ev.V.public_rule(z,lib[k],ip[k]);E=ev.Board(W,cfg,k,z,b,'practice',w,early[k],late[k],fh);rng=rng_for(i,k,'practice',w,wire);records=[]
    for h0 in rng.permutation(np.flatnonzero(z['reach']))[:4 if wire else 12]:
     h=int(h0);r,pack=ev.ordinary(E,L[k],z,h,parent[k],rng);records.append(r);ns.update(ordinary=1,fail=int(r['failed']),eligible=int(pack is not None))
     if pack is None:continue
     tr,trip=pack;bank,res=models[k];sc=bank.from_public(tr,r['g'],r['opts']);q=query(sc,res)
     E.stage='issue';E.log('ask410',h,q);E.stage='first_probe';obs=trip(0,[q]);E.stage='practice_alternatives';E.log('teach_on_other_tapes',h,list(range(6)));tt=[trip(t,range(6)) for t in range(1,5)];r.update(q=q,obs=obs,tapes=tt)
    dump(d/(k+'_cases.json'),records);cc.update(E.ct)
  dump(d/'usage.json',dict(native=cc,up=up,aux=aux));cost.update(cc)
 return dict(i=i,n=ns,cost=cost,screen=screen,seconds=time.monotonic()-start)
def main():
 mode,name=sys.argv[1:3];ids=modes(mode);out=begin_out(name);st=time.monotonic();dump(out/'start.json',dict(mode=mode,sources=ids,sha={n:sha(HERE/n) for n in ('PROTOCOL.md','MODEL.md','infra410.py','acquire410.py')}))
 with ProcessPoolExecutor(len(ids)) as pool:rows=list(pool.map(collect,[(i,out,mode=='wire') for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rows));print([(x['i'],x['n']) for x in rows],flush=True)
if __name__=='__main__':main()

