from source420 import *
def worker(arg):
 i,out,wire=arg;st=world20(i,out,wire);N=base_net();M=oldactor(False);ch=learned(False);start=time.monotonic();w=0;ct=Counter();phy=Counter()
 while w<(1 if wire else 60) and (w==0 or time.monotonic()-start<1800):
  pan=panels19(st,w,'practice')
  for k in 'UT':
   dest=out/'capture'/str(i)/f'window_{w}_{k}';dest.mkdir()
   with gzip.open(dest/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,es,n,gr=common19(st,pan,k,i,w,wire,'practice',f,N,M);ct.update(n);fund=set(gr['0']+gr['1']);study={u:askone(M,ch,c)[0] for u,c in cs.items() if u in fund or c['inc']};obs_marker(f,'study20',study)
    for u,j in study.items():
     c=cs[u];a=c['job'];a.E.stage='paid20';rows[u]['O20']=[actual(a,t,[c['tar'][j]]) for t in range(4,16)]
    obs_marker(f,'seal20',study)
    for u in study:
     c=cs[u];a=c['job'];a.E.stage='future20';rows[u]['Y20']=[compact(actual(a,t,c['tar'])) for t in range(24,48)]
    dump(dest/'records.json',dict(rows=rows,funded=gr,study=study));ct.update(study=len(study),paid_wholes=12*len(study),future_wholes=48*len(study));[phy.update(a.ct) for a in es]
  w+=1
 return dict(i=i,windows=w,wall=time.monotonic()-start,counts=ct,physical=phy)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=P20/('wire_practice' if wire else 'practice1');ids=[0] if wire else list(range(8))
 if not wire:assert read(P20/'wire_practice'/'audit.json')['complete']
 begin(out);st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,v419=sha(V19/'fit1'/'exit.json'),versions={s:sha(P20/s) for s in ('PROTOCOL.md','MODEL.md','source420.py','practice420.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rs));print([(r['i'],r['counts']) for r in rs])

