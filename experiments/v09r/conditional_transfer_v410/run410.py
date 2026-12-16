from infra410 import *
from reader410 import Head,Decision,ROLES
from learner407 import design
def experiment(E,L,z,h,parent,rng,bank,res,head,archive):
 r,pack=ev.ordinary(E,L,z,h,parent,rng)
 if pack is None:return r
 tr,trip=pack;o=r['opts'];g=r['g'];x=design(tr,g,o);sc=bank.from_public(tr,g,o);q=query(sc,res);dec=Decision(sc,x,q,head,archive)
 E.stage='pre_issued';E.log('plans410',h,dec.qs,dec.noms,dec.foil,dec.donor)
 E.stage='real_probe';obs=trip(0,dec.qs.values())
 nom=dec.nominations(obs['y']);E.stage='nomination';E.log('nom410',h,nom)
 E.stage='whole_one';one=trip(1,nom.values());E.stage='whole_two';two=trip(2,nom.values())
 keep={k:a if one['y'][a][1]+two['y'][a][1]+(obs['y'][a][1] if k in ('direct3','old_direct3') else 0)>0 else -1 for k,a in nom.items()}
 E.stage='lock';E.log('lock410',h,keep);E.stage='fresh_visits';future=[trip(t,range(6)) for t in range(3,11)]
 r.update(q=dec.qs,nom=nom,keep=keep,obs=obs,one=one,two=two,future=future,foil=dec.foil,donor=dec.donor);return r
def worker(args):
 i,out,src,wire=args;cfg,W,lib,ip,early,late=world(i,out/'capture',wire);L={k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'};parent={k:ev.oldmodel(i,k) for k in 'UT'};models={k:previous(i,k) for k in 'UT'};hs={};heads={}
 for k in 'UT':
  f0,f1=[src/'models'/str(i)/(k+'_'+tag+'.npz') for tag in ('full','archive')];heads[k]=(Head(f0),Head(f1));hs[k]=[sha(f0),sha(f1)]
 md=out/'models'/str(i);md.mkdir();dump(md/'frozen.json',hs);ns=Counter();cost=Counter();screen=Counter();st=time.monotonic()
 for w in range(1 if wire else 16):
  Z,_,d,up,aux=W.panel('blind',w,84);screen.update(up);screen.update(aux);cc=Counter()
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fh:
   for k in 'UT':
    z=Z[k];b,_=ev.V.public_rule(z,lib[k],ip[k]);E=ev.Board(W,cfg,k,z,b,'blind',w,early[k],late[k],fh);rng=rng_for(i,k,'blind',w,wire);records=[]
    for h0 in rng.permutation(np.flatnonzero(z['reach']))[:4 if wire else 15]:
     r=experiment(E,L[k],z,int(h0),parent[k],rng,*models[k],*heads[k]);records.append(r);ns.update(ordinary=1,fail=int(r['failed']),eligible=int('q' in r))
    dump(d/(k+'_cases.json'),records);cc.update(E.ct)
  dump(d/'usage.json',dict(native=cc,up=up,aux=aux));cost.update(cc)
 return dict(i=i,n=ns,cost=cost,screen=screen,seconds=time.monotonic()-st)
def main():
 mode,model,name=sys.argv[1:4];ids=modes(mode);src=HERE/model;assert read(src/'exit.json')['complete'] and read(src/'start.json')['mode']==mode;out=begin_out(name);st=time.monotonic()
 dump(out/'start.json',dict(mode=mode,sources=ids,model=model,model_exit=sha(src/'exit.json'),sha={n:sha(HERE/n) for n in ('PROTOCOL.md','reader410.py','run410.py','infra410.py')}))
 with ProcessPoolExecutor(len(ids)) as pool:rr=list(pool.map(worker,[(i,out,src,mode=='wire') for i in ids]))
 dump(out/'exit.json',dict(complete=True,workers=rr,wall=time.monotonic()-st));print([(z['i'],z['n']) for z in rr],flush=True)
if __name__=='__main__':main()

