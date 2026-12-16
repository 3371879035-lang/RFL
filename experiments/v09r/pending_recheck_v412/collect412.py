from infra412 import *
def worker(arg):
 i,out,wire=arg;c,W,lib,ip,e,l,md,head,L,prev=setup(i,out,wire);t0=time.monotonic();w=0;counts=Counter();cost=Counter();upstream=Counter()
 while True:
  Z,_,dp,aa,bb=W.panel('practice',w,84);cc=Counter();upstream.update(aa);upstream.update(bb)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];ref,_=ev.V.public_rule(z,lib[k],ip[k]);E=Board(W,c,k,z,ref,'practice',w,e[k],l[k],f);rg=rng_for(i,k,'practice',w,wire);rr=[]
    for x in rg.permutation(np.flatnonzero(z['reach']))[:12 if wire else 20]:
     r,p=ev.ordinary(E,L[k],z,int(x),prev[k],rg);rr.append(r);counts.update(ordinary=1,fail=int(r['failed']),usable=int(p is not None))
     if not p:continue
     tr,trip=p;ct,h,sc=do1(E,tr,md[k],head,r,trip);b=r['b0'];q=r['q'];s=r['s']
     E.stage='issue_third';E.log('train412',r['h'],b,list(range(6)));E.stage='third_live';f0=trip(2,range(6));o=r['first_test']['y'][q][1];v=r['second_test']['y'][s][1];keep=samekeep(q,o,s,v,b,f0['y'][b][1])
     E.stage='lock';E.log('retain412',r['h'],keep);E.stage='teaching_branch';f1=trip(3,range(6));E.stage='teaching_visits';fs=[trip(n,range(6)) for n in range(4,8)];r.update(b=b,third=f0,extra=f1,keep=keep,future=fs)
    dump(dp/(k+'_cases.json'),rr);cc.update(E.ct)
  dump(dp/'usage.json',dict(native=cc,screen=aa,aux=bb));cost.update(cc);w+=1;dt=time.monotonic()-t0
  if (wire and w>=2) or (not wire and (dt>=1800 or w>=220)):break
 return dict(i=i,n=counts,cost=cost,upstream=upstream,waves=w,seconds=dt)
def main():
 mode,name=sys.argv[1:3];ids=modes(mode);wire=mode=='wire';o=make(name);tick=time.monotonic();dump(o/'start.json',dict(mode=mode,sources=ids,sha={f:sha(P/f) for f in ('MODEL.md','PROTOCOL.md','infra412.py','collect412.py')},frozen=sha(FROZEN)))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,o,wire) for i in ids]))
 dump(o/'exit.json',dict(complete=True,workers=rr,wall=time.monotonic()-tick));print([(r['i'],r['n']) for r in rr])
if __name__=='__main__':main()
