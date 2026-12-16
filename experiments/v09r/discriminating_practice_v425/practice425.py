from source425 import *
def work(arg):
 i,o=arg;st=world425(i,o,False);N=base_net();M=oldactor(False);tm=time.monotonic();ct=Counter();ph=Counter();w=0
 while w<48 and (not w or time.monotonic()-tm<1800):
  pan=panels19(st,w,'practice')
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';fo.mkdir()
   with gzip.open(fo/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as g:
    rows,cs,boards,n,gr=common19(st,pan,k,i,w,False,'practice',g,N,M);ct.update(n);fund=set(gr['0']+gr['1']);study=[u for u,d in cs.items() if u in fund or d['inc']];obs_marker(g,'practice19',study)
    for u in study:
     c=cs[u];j=c['job'];j.E.stage='paired19';rows[u]['paired19']=[actual(j,t,c['tar']) for t in range(4,16)]
    obs_marker(g,'future19',study)
    for u in study:
     c=cs[u];j=c['job'];j.E.stage='label19';rows[u]['future19']=[compact(actual(j,t,c['tar'])) for t in range(24,48)]
    ct.update(study=len(study),paired_wholes=24*len(study),future_wholes=48*len(study));dump(fo/'records.json',dict(rows=rows,funded=gr,study=study));[ph.update(b.ct) for b in boards]
  w+=1
 return dict(i=i,counts=ct,physical=ph,windows=w,wall=time.monotonic()-tm)
if __name__=='__main__':
 o=P25/'practice1'
 if sys.argv[1]=='run':
  begin(o);tm=time.monotonic();dump(o/'start.json',dict(ids=list(range(8)),origin=781142500000,plan=sha(P25/'PROTOCOL.md'),source=sha(P25/'practice425.py'),world=sha(P25/'source425.py')))
  with ProcessPoolExecutor(8) as ex:r=list(ex.map(work,[(i,o) for i in range(8)]))
  dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-tm,workers=r));print([(z['i'],z['windows'],z['counts']['study']) for z in r])
 else:
  from read419 import extract_worker
  from trace422 import extract
  s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and s['plan']==sha(P25/'PROTOCOL.md') and s['source']==sha(P25/'practice425.py')
  with ProcessPoolExecutor(8) as ex:r=list(ex.map(extract_worker,[(i,o,False) for i in s['ids']]))
  for a,b in zip(e['workers'],r):assert a['counts']==b['counts'] and a['physical']==b['physical']
  dump(o/'audit.json',dict(complete=True,workers=r));dest=P25/'trace1';dest.mkdir()
  with ProcessPoolExecutor(8) as ex:h=list(ex.map(extract,[(i,o,dest) for i in s['ids']]))
  dump(dest/'done.json',dict(complete=True,workers=h,practice=sha(o/'audit.json')));print([(x['i'],x['roots']) for x in h])
