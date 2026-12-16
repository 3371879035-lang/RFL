from env409 import *
from history409 import HistoryFit
def worker(args):
 i,out,wire=args;md=out/'models'/str(i);md.mkdir();cfg,W,lib,ip,early,late=setup(i,out,wire);L={k:Learner(V5/'feedback_v405',i,k) for k in 'UT'};prev={k:oldmodel(i,k) for k in 'UT'};fits={k:HistoryFit() for k in 'UT'}
 start=time.monotonic();w=0;total=Counter();cost=Counter();screen=Counter()
 while True:
  Z,_,d,up,ux=W.panel('practice',w,84);screen.update(up);screen.update(ux);cc=Counter()
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,cfg,k,z,b,'practice',w,early[k],late[k],f);rng=genrng(i,k,'practice',w,wire);items=[];rows=[]
    for h in rng.permutation(np.flatnonzero(z['reach']))[:5 if wire else 10]:
     r,p=ordinary(E,L[k],z,int(h),prev[k],rng);items.append(r);total.update(ordinary=1,failed=int(r['failed']),eligible=int(p is not None))
     if p is None:continue
     tr,trip=p;E.stage='experience';tt=[trip(t,range(6)) for t in range(7)];r['tapes']=tt;rows.append(record(r['rt'],tr,r['g'],r['opts'],[[v['y'][s] for s in range(6)] for v in tt]))
    put(d/(k+'_cases.json'),items);cc.update(E.ct);fits[k].add(rows)
  put(d/'usage.json',dict(native=cc,up=up,aux=ux));cost.update(cc);w+=1;elapsed=time.monotonic()-start
  if (wire and w==2) or (not wire and (elapsed>=1200 or w>=700)):break
 for k in 'UT':fits[k].save(md/(k+'.npz'))
 res=dict(i=i,waves=w,seconds=elapsed,counts=total,native=cost,screen=screen,lines={k:len(h.h) for k,h in fits.items()});put(md/'end.json',res);return res
def main():
 wire=sys.argv[1]=='wire';assert sys.argv[1] in ('wire','formal');out=openout(sys.argv[2]);ids=[2] if wire else list(range(8));st=time.monotonic();fs=[P/n for n in ('PROTOCOL.md','collect409.py','history409.py','env409.py')]+[V8/'portable408.py',V7/'learner407.py'];put(out/'start.json',dict(mode=sys.argv[1],sources=ids,sha={v.name:sha(v) for v in fs}))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,out,wire) for i in ids]))
 put(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rr));print([(r['i'],r['counts'],r['seconds']) for r in rr],flush=True)
if __name__=='__main__':main()

