from source418 import *
def worker(arg):
 i,out,wire=arg;c,S,lib,ip,e,l,md,L,old=world18(i,out,wire);N=base_net();ct=Counter();ph=Counter();st=time.monotonic();w=0
 while w<(1 if wire else 80) and (not w or time.monotonic()-st<1800):
  Z,_,dp,aa,bb=S.panel('practice',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
   for k in 'UT':
    z=Z[k];E=make_board(S,c,k,z,lib,ip,e,l,'practice',w,log);rg=rng18(i,k,w,wire,False);rows=[]
    for h in rg.permutation(np.flatnonzero(z['reach']))[:(5 if wire else 18)]:
     r,j=prim(E,L[k],z,int(h),old[k],rg,md[k],N);rows.append(r);ct.update(ordinary=1,failed=r['failed'])
     if j is None:continue
     tar=targets(r);E.stage='issue18';E.log('teach18',int(h),tar);E.stage='practice18';r['trials']=[actual(j,t,tar) for t in range(3,7)];E.stage='future18';r['later']=[compact(actual(j,t,tar)) for t in range(10,22)];ct.update(eligible=1,supported=r['base']>=0,practice_wholes=8,future_wholes=24)
    dump(dp/(k+'_cases.json'),rows);ph.update(E.ct)
  dump(dp/'setup.json',dict(ordinary=aa,aux=bb));w+=1
 return dict(i=i,panels=w,wall=time.monotonic()-st,counts=ct,physical=ph)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=F/('wire_practice' if wire else 'practice1');ids=[0] if wire else list(range(8));begin(out);st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,sha={n:sha(F/n) for n in ('practice418.py','source418.py','DESIGN.md')}))
 if not wire:assert read(F/'wire_practice'/'audit.json')['complete']
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rs));print(rs)

