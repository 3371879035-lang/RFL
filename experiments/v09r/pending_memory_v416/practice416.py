from shared416 import *
def worker(args):
 i,out,wire=args;c,S,lib,ip,e,l,md,L,old=setup416(i,out,wire);N=base_net();ct=Counter();pc=Counter();st=time.monotonic();w=0
 while w<(1 if wire else 80) and (w==0 or time.monotonic()-st<1800):
  Z,_,dp,aa,bb=S.panel('practice',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as raw:
   for k in 'UT':
    z=Z[k];E=make_board(S,c,k,z,lib,ip,e,l,'practice',w,raw);rg=rng(i,k,w,wire);cases=[]
    for hh in rg.permutation(np.flatnonzero(z['reach']))[:(4 if wire else 24)]:
     r,j=prim(E,L[k],z,int(hh),old[k],rg,md[k],N);cases.append(r);ct.update(ordinary=1,failed=r['failed'])
     if j is None:continue
     ct['eligible']+=1
     if r['base']>=0:continue
     menu=[r['f']['pre'],r['f']['other']];E.stage='training_issue';E.log('teach414',r['h'],menu);E.stage='training';te=[trip(j,t,menu) for t in range(3,15)];r['paired']=te;ct.update(opened=1,pilot=8,judgment=16)
    dump(dp/(k+'_cases.json'),cases);pc.update(E.ct)
  dump(dp/'setup.json',dict(ordinary=aa,aux=bb));w+=1
 return dict(i=i,waves=w,seconds=time.monotonic()-st,counts=ct,physical=pc)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=P/('wire_practice' if wire else 'practice1');ids=[0] if wire else list(range(8))
 if not wire:assert read(P/'wire_practice'/'audit.json')['complete']
 begin(out);st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,hashes={s:sha(P/s) for s in ('MODEL.md','PROTOCOL.md','shared416.py','practice416.py')},base=sha(V/'fit1'/'short.npz')))
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rs));print([(r['waves'],r['counts']) for r in rs],flush=True)

