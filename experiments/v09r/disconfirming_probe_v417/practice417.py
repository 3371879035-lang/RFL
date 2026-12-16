from core417 import *
def worker(arg):
 i,out,wire=arg;c,S,lib,ip,e,l,md,L,old=world(i,out,wire);N=base_net();ct=Counter();phy=Counter();st=time.monotonic();w=0
 while w<(1 if wire else 60) and (not w or time.monotonic()-st<1800):
  Z,_,dp,aa,bb=S.panel('practice',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];E=make_board(S,c,k,z,lib,ip,e,l,'practice',w,f);rg=rand(i,k,w,wire);rows=[]
    for h in rg.permutation(np.flatnonzero(z['reach']))[:(4 if wire else 18)]:
     r,j=prim(E,L[k],z,int(h),old[k],rg,md[k],N);rows.append(r);ct.update(ordinary=1,failed=r['failed'])
     if j is None:continue
     p=menu(r);target=targets(r);E.stage='issue';E.log('teach414',int(h),p,target);E.stage='probe';r['diag']=[actual(j,t,p) for t in range(3,6)];E.stage='confirm';r['confirm']=[actual(j,t,target) for t in range(6,9)];E.stage='judge';r['future']=[actual(j,t,target) for t in range(9,17)];ct.update(eligible=1,supported=r['base']>=0,diagnoses=3*len(p),confirmations=6,judgments=16)
    dump(dp/(k+'_cases.json'),rows);phy.update(E.ct)
  dump(dp/'setup.json',dict(ordinary=aa,aux=bb));w+=1
 return dict(i=i,waves=w,wall=time.monotonic()-st,counts=ct,physical=phy)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';o=D/('wire_practice' if wire else 'practice1');ids=[0] if wire else list(range(8))
 if not wire:assert read(D/'wire_practice'/'audit.json')['complete']
 begin(o);st=time.monotonic();dump(o/'start.json',dict(wire=wire,ids=ids,hash={s:sha(D/s) for s in ('MODEL.md','PROTOCOL.md','core417.py','practice417.py')},base=sha(V/'fit1'/'short.npz'),parent=sha(selected416(False))))
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(worker,[(i,o,wire) for i in ids]))
 dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rs));print([r['counts'] for r in rs])

