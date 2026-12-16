from source420 import *
from actor420 import Reader,DU,VAL,marginal,conjugate
def loader(wire):
 o=P20/('wire_fit' if wire else 'fit1');e=read(o/'exit.json');files=[o/r['best']['path'] for r in e['runs']];assert e['complete'] and all(sha(file)==r['best']['sha'] for file,r in zip(files,e['runs']));return Reader(files,e['conjugate']['kappa'])
def issue20(M,ch,V,c):
 j,ctx,d=askone(M,ch,c);paper=V.before(ctx,c['inc'],c['s'],c['o'],j,c['stats']);v=c['v'];oldstop=int(v['old'][0]);assert v['route'][0,j].tolist()==paper['routes']['old'] and oldstop==paper['oldstop'] and int(v['pre'][0,j])==paper['routes']['old_mask'][0];paper['old_null']=bool((v['route'][0]==oldstop).all());paper['nomination_relative']=int(j!=c['s']);return paper
def worker(arg):
 i,out,wire=arg;st=world20(i,out,wire);N=base_net();M=oldactor(False);ch=learned(False);V=loader(wire);ct=Counter();ph=Counter();start=time.monotonic()
 for w in range(1 if wire else 20):
  pan=panels19(st,w,'blind')
  for k in 'UT':
   fd=out/'capture'/str(i)/f'window_{w}_{k}';fd.mkdir()
   with gzip.open(fd/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,es,n,gr=common19(st,pan,k,i,w,wire,'blind',f,N,M);ct.update(n);p={u:issue20(M,ch,V,cs[u]) for u in gr['0']+gr['1']};obs_marker(f,'predict20',p);locks={}
    for u,card in p.items():
     rc=rows[u];c=cs[u];a=c['job'];j=card['ask'];a.E.stage='exam20';zz=[];locks[u]=[]
     for t in range(4,8):
      z=actual(a,t,[c['tar'][j]]);o=token(z,c['tar'][j]);dec={arm:rt[o] for arm,rt in card['routes'].items()};obs_marker(f,'answer20',u,t,j,o,dec);locks[u].append(dec);zz.append(z)
     rc['paid20']=zz
    obs_marker(f,'seal20',locks)
    for u in p:
     c=cs[u];a=c['job'];a.E.stage='held20';rows[u]['held20']=[compact(actual(a,t,c['tar'])) for t in range(24,56)]
    obs_marker(f,'end20',len(p));dump(fd/'records.json',dict(rows=rows,funded=gr,predictions=p,locks=locks));ct.update(paid_wholes=4*len(p),held_wholes=64*len(p));[ph.update(a.ct) for a in es]
 return dict(i=i,counts=ct,windows=1 if wire else 20,physical=ph,wall=time.monotonic()-start)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=P20/('wire_exam' if wire else 'exam1');fit=P20/('wire_fit' if wire else 'fit1');ids=[0] if wire else list(range(8))
 if not wire:assert read(P20/'wire_exam'/'audit.json')['complete']
 begin(out);st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,fit=sha(fit/'exit.json'),v419=sha(V19/'fit1'/'exit.json'),versions={n:sha(P20/n) for n in ('PROTOCOL.md','MODEL.md','actor420.py','source420.py','exam420.py','audit420.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:r=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=r));print([(a['i'],a['counts']) for a in r])

