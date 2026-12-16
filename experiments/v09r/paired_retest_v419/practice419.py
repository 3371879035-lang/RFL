from source419 import *
def worker(arg):
 i,out,wire=arg;st=world19(i,out,wire);N=base_net();M=oldactor(False);start=time.monotonic();w=0;ct=Counter();physical=Counter()
 while w<(1 if wire else 36) and (w==0 or time.monotonic()-start<1800):
  panels=panels19(st,w,'practice')
  for k in 'UT':
   dest=out/'capture'/str(i)/f'window_{w}_{k}';dest.mkdir()
   with gzip.open(dest/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,boards,cnt,groups=common19(st,panels,k,i,w,wire,'practice',f,N,M);ct.update(cnt);chosen=set(groups['0']+groups['1']);study=[u for u,d in cs.items() if u in chosen or d['inc']];obs_marker(f,'practice19',study)
    for u in study:
     r=rows[u];d=cs[u];j=d['job'];tar=d['tar'];j.E.stage='paired19';r['paired19']=[actual(j,t,tar) for t in range(4,16)]
    obs_marker(f,'future19',study)
    for u in study:
     r=rows[u];d=cs[u];j=d['job'];j.E.stage='label19';r['future19']=[compact(actual(j,t,d['tar'])) for t in range(24,48)]
    ct.update(study=len(study),paired_wholes=len(study)*24,future_wholes=len(study)*48);dump(dest/'records.json',dict(rows=rows,funded=groups,study=study));[physical.update(E.ct) for E in boards]
  w+=1
 return dict(i=i,windows=w,wall=time.monotonic()-start,counts=ct,physical=physical)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=P19/('wire_practice' if wire else 'practice1');ids=[0] if wire else list(range(8))
 if not wire:assert read(P19/'wire_practice'/'audit.json')['complete']
 begin(out);st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,v418=sha(V18/'fit1'/'exit.json'),versions={n:sha(P19/n) for n in ('source419.py','practice419.py','PROTOCOL.md')}))
 with ProcessPoolExecutor(len(ids)) as pp:rr=list(pp.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rr));print([(v['i'],v['counts']) for v in rr])

