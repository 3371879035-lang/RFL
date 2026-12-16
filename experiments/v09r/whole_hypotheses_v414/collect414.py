from common414 import *
def worker(arg):
 i,out,wire=arg;c,S,lib,ip,e,l,md,head,L,old=setup(i,out,wire);start=time.monotonic();ct=Counter();cost=Counter();w=0
 while w<(1 if wire else 96) and (w==0 or time.monotonic()-start<1800):
  Z,_,dp,aa,bb=S.panel('practice',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as raw:
   for k in 'UT':
    z=Z[k];ref,_=ev.V.public_rule(z,lib[k],ip[k]);E=Board(S,c,k,z,ref,'practice',w,e[k],l[k],raw);rg=np.random.default_rng(seed(i,k,w,wire,'practice'));pr=np.random.default_rng(seed(i,k,w,wire,'practice',77713));cases=[]
    arr=rg.permutation(np.flatnonzero(z['reach']))[:(6 if wire else 16)]
    for h in arr:
     r,pack=ordinary(E,L[k],z,int(h),old[k],rg);cases.append(r);ct.update(ordinary=1,failed=r['failed'])
     if pack is None:continue
     j=Job(E,r,pack,md[k]);q=j.q;extra=sorted(int(x) for x in pr.choice(np.arange(6,len(j.ps)),min(4,len(j.ps)-6),replace=False));menu=list(range(6))+extra
     E.stage='before_teach';E.log('teach414',r['h'],q,menu);E.stage='first';f=j.tour(0,[q]);E.stage='teaching';tm=[j.tour(t,menu) for t in [1,2,4,5,6,7]];r.update(q=q,menu=menu,first_test=f,teaching=tm)
     ct.update(eligible=1,compound_trials=len(extra)*6)
    dump(dp/(k+'_cases.json'),cases);cost.update(E.ct)
  dump(dp/'setup.json',dict(ordinary=aa,aux=bb));w+=1
 return dict(i=i,waves=w,seconds=time.monotonic()-start,counts=ct,physical=cost)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=H/('wire_teach1' if wire else 'teach1')
 if not wire:assert read(H/'wire_teach1'/'audit.json')['complete']
 begin(out);t=time.monotonic();ids=[0] if wire else list(range(8));dump(out/'start.json',dict(wire=wire,ids=ids,seconds=1800,waves_cap=96,sha={k:sha(H/k) for k in ('MODEL.md','PROTOCOL.md','common414.py','features414.py','collect414.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-t,workers=rr));print([(r['i'],r['waves'],r['counts']) for r in rr])

