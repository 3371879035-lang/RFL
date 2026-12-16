from shared415 import *
def worker(args):
 i,out,wire=args;c,S,lib,ip,e,l,md,head,L,old=world415(i,out,wire);ct=Counter();physical=Counter();start=time.monotonic()
 for w in range(1 if wire else 12):
  Z,_,dp,aa,bb=S.panel('practice',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as raw:
   for k in 'UT':
    z=Z[k];ref,_=ev.V.public_rule(z,lib[k],ip[k]);E=Board(S,c,k,z,ref,'practice',w,e[k],l[k],raw);rg=rng415(i,k,w,wire);cases=[]
    for hh in rg.permutation(np.flatnonzero(z['reach']))[:(3 if wire else 16)]:
     r,pk=ordinary(E,L[k],z,int(hh),old[k],rg);cases.append(r);ct.update(ordinary=1,failed=r['failed'])
     if pk is None:continue
     j=Job(E,r,pk,md[k]);menu=list(range(len(j.ps)));E.stage='before_teach';E.log('teach414',r['h'],j.q,menu);E.stage='first';one=j.tour(0,[j.q]);E.stage='teaching';te=[j.tour(t,menu) for t in range(1,9)]
     r.update(q=j.q,menu=menu,first_test=one,teaching=te);ct.update(eligible=1,whole_trial_visits=(len(menu)-6)*8,all_menu_visits=len(menu)*8)
    dump(dp/(k+'_cases.json'),cases);physical.update(E.ct)
  dump(dp/'setup.json',dict(ordinary=aa,aux=bb))
 return dict(i=i,counts=ct,physical=physical,seconds=time.monotonic()-start)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=ROOT/('wire_practice' if wire else 'practice1');ids=[0] if wire else list(range(8))
 if not wire:assert read(ROOT/'wire_practice'/'audit.json')['complete']
 begin(out);start=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,source={p:sha(ROOT/p) for p in ('shared415.py','practice415.py','MODEL.md','PROTOCOL.md')}))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-start,workers=rr));print([r['counts'] for r in rr],flush=True)

