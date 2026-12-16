from infra411 import *
def block(r,trip,tr,md,E,W,stats):
 g=r['g'];ct=Context(tr,g,r['opts'],*md);q=ct.q;h0=r['h'];E.stage='inquiry';E.log('q411',h0,q)
 E.stage='probe';first=trip(0,[q]);o=first['y'][q];s,c=ct.first(o);E.stage='incumbent';E.log('s411',h0,s,c);E.stage='try_incumbent';second=trip(1,[s]);y=second['y'][s]
 h=Question(ct,o,y);scores=h.score(W,'full');b=h.pick(scores);forecast=h.promise(b);E.stage='proposal';E.log('b411',h0,b,scores,forecast)
 # Everyone asks a concrete third question before any of its outcomes. Other branches teach only after lock.
 E.stage='third_live';live=trip(2,range(6));observed=live['y'][b];accept=samekeep(q,o[1],s,y[1],b,observed[1]);post=h.post(b,observed);E.stage='lock';E.log('k411',h0,accept,post)
 E.stage='second_teacher_branch';rep=trip(3,range(6));E.stage='fresh_teaching';future=[trip(t,range(6)) for t in range(4,8)]
 A=np.asarray([[v['y'][j] for j in range(6)] for v in (live,rep)]);F=np.asarray([[v['y'][j] for j in range(6)] for v in future]);z=credit(h,A,F);stats.teach(h,z,1.)
 r.update(q=q,s=s,c=c,b=b,first_test=first,second_test=second,third=live,extra=rep,keep=accept,future=future,credit=z);return int(np.ptp(z)>1.e-12)
def worker(args):
 i,out,origin,wire=args;md=out/'models'/str(i);md.mkdir();base=Stats.load(origin/'base.npz');data=Stats();c,W,lib,ip,early,late=world(i,out,wire);L={k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:ev.oldmodel(i,k) for k in 'UT'};models={k:source(i,k) for k in 'UT'};tot=Counter();native=Counter();screen=Counter()
 st=time.monotonic();w=0;half=None;weights=base.fit()
 while True:
  Z,_,d,up,aux=W.panel('practice',w,84);cc=Counter();screen.update(up);screen.update(aux)
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=ev.V.public_rule(z,lib[k],ip[k]);E=ev.Board(W,c,k,z,b,'practice',w,early[k],late[k],f);rng=rng_for(i,k,'practice',w,wire);items=[]
    for hh in rng.permutation(np.flatnonzero(z['reach']))[:4 if wire else 10]:
     r,pack=ev.ordinary(E,L[k],z,int(hh),prev[k],rng);items.append(r);tot.update(ordinary=1,fail=int(r['failed']),eligible=int(pack is not None))
     if pack is not None:tot.update(choices_differ=block(r,pack[1],pack[0],models[k],E,weights,data))
    dump(d/(k+'_cases.json'),items);cc.update(E.ct)
  dump(d/'usage.json',dict(native=cc,up=up,aux=aux));native.update(cc);w+=1
  joint=Stats();joint.add(base);joint.add(data);weights=joint.fit();dt=time.monotonic()-st
  if half is None and (wire or dt>=900 or w>=225):
   data.save(md/'half.npz');half=dict(wave=w,seconds=dt,weight=data.weight);dump(md/'half.json',half)
  if wire and w>=2 or (not wire and (dt>=1800 or w>=450)):break
 data.save(md/'full.npz');rr=dict(i=i,counts=tot,cost=native,screen=screen,waves=w,seconds=dt,half=half);dump(md/'exit.json',rr);return rr
def main():
 mode,orig,name=sys.argv[1:4];ids=modes(mode);origin=P/orig;assert read(origin/'start.json')['mode']==mode and sha(origin/'base.npz')==read(origin/'exit.json')['base']
 out=prep(name);st=time.monotonic();dump(out/'start.json',dict(mode=mode,sources=ids,history=orig,base=sha(origin/'base.npz'),sha={n:sha(P/n) for n in ('practice411.py','decision411.py','MODEL.md','PROTOCOL.md','infra411.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rows=list(ex.map(worker,[(i,out,origin,mode=='wire') for i in ids]))
 ds={}
 for tag in ('history','half','full'):
  base=Stats.load(origin/'base.npz')
  if tag!='history':
   for i in ids:base.add(Stats.load(out/'models'/str(i)/(tag+'.npz')))
  w=base.fit();ds.update({tag+'_'+k:val for k,val in w.items()})
 with (out/'freeze.npz').open('xb') as f:np.savez_compressed(f,**ds)
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rows,frozen=sha(out/'freeze.npz')));print([(z['i'],z['counts'],z['seconds']) for z in rows])
if __name__=='__main__':main()

