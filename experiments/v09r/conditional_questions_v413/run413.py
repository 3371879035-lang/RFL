from common413 import *
from actor413 import ARMS,Actor,category,features,five,post,plan,decision
def key(r,j):return (r['g'],*r['opts'][j])
def prep(E,L,z,prev,rg,r2,md,head,M):
 cases=[];jobs={};anchors=[]
 def third(n,last):
  d=jobs[n];r=d['r'];E.stage='issue_third';E.log('ticket413',r['h'],last)
  E.stage='third';f=d['trip'](2,last.values());q,s=r['q'],r['s'];o=r['first_test']['y'][q];v=r['second_test']['y'][s]
  final={k:int(samekeep(q,o[1],s,v[1],j,f['y'][j][1])) for k,j in last.items()}
  r.update(last=last,third=f,final=final);E.stage='lock';E.log('lock413',r['h'],final)
 for n,hh in enumerate(rg.permutation(np.flatnonzero(z['reach']))[:64]):
  r,pack=ev.ordinary(E,L,z,int(hh),prev,rg);cases.append(r);r['n']=n
  if pack is None:continue
  tr,trip=pack;ct,_,sc=do1(E,tr,md,head,r,trip);q,s,b=r['q'],r['s'],r['b0'];o=r['first_test']['y'][q];v=r['second_test']['y'][s]
  keys,x=features(ct.x,ct.opts,r['g'],q,s,o,v);G,C=M.predict(keys,x)
  jobs[n]=dict(r=r,trip=trip,G=G,C=C,exam=set())
  if n<16:
   third(n,dict.fromkeys(ARMS,b));t=r['third']['y'][b];un=[]
   if r['final']['v411']==-1:
    for j in dict.fromkeys([s,b]):
     if all(f[1]==0 for a,f in ((q,o),(s,v),(b,t)) if a==j):un.append(j);anchors.append((n,j))
   r['pending']=un
 # Two cohorts are publicly visible pending jobs. Match by exact program, without reading probe/target thirds.
 freeQ={n for n in jobs if 16<=n<44};freeR={n for n in jobs if n>=44};usedA=set();blocks=[];querylast={}
 def matches(pool,prog,different):
  ans=[]
  for n in sorted(pool):
   r=jobs[n]['r']
   for j in range(6):
    if key(r,j)==prog and (not different or j!=r['b0']):ans.append((n,j));break
  return ans
 def desc(n,j):return (n,j,jobs[n]['G'],jobs[n]['C'])
 def numbers(n,j):
  d=jobs[n];return [d['G'][j].tolist(),d['C'][j].tolist()]
 for an,aj in anchors:
  if an in usedA:continue
  prog=key(cases[an],aj);offers=matches(freeQ,prog,False)[:3]
  if len(offers)<2:continue
  targets=matches(freeR,prog,True)
  if not targets:continue
  tn,tj=targets[0];b=cases[tn]['b0'];p=plan([desc(*x) for x in offers],desc(tn,tj),b,int(r2.integers(len(offers))))
  B=dict(anchor=[an,aj],program=list(prog),offers=offers,target=[tn,tj],plan=p,forecasts=[numbers(n,j) for n,j in offers],target_f=[numbers(tn,tj),numbers(tn,b)])
  E.stage='precommit';E.log('question413',cases[tn]['h'],B);blocks.append(B)
  for i,(n,j) in enumerate(offers):
   freeQ.remove(n);jobs[n]['exam'].add(j);querylast[n]={arm:(j if p['indices'].get(arm)==i else cases[n]['b0']) for arm in ARMS}
  freeR.remove(tn);jobs[tn]['exam'].update([tj,b]);usedA.add(an)
 for n,d in jobs.items():
  if 16<=n<44:third(n,querylast.get(n,dict.fromkeys(ARMS,cases[n]['b0'])))
 targetlast={}
 for B in blocks:
  tn,tj=B['target'];p=B['plan'];b=cases[tn]['b0'];w={};obs={};last={'v411':b}
  for arm,i in p['indices'].items():
   n,j=B['offers'][i];r=cases[n];assert r['last'][arm]==j
   h=r['third']['y'][j];pg,pc=B['forecasts'][i];cc=max(0,category(h)-1);obs[arm]=h
   w[arm]=(.5 if arm=='no_read' else 1. if arm=='context_only' else float(post(five(pg[:6]),five(pc[:6]))[cc]))
   last[arm]=tj if decision(p['dg'],p['dc'],w[arm]) else b
  B.update(w=w,obs=obs);targetlast[tn]=last;E.stage='after_receipt';E.log('read413',cases[tn]['h'],w,obs,last)
 for n in jobs:
  if n>=44:third(n,targetlast.get(n,dict.fromkeys(ARMS,cases[n]['b0'])))
 E.stage='sealed';E.log('seal413',-1,[[n,d['r']['final']] for n,d in jobs.items()])
 for n,d in jobs.items():
  r=d['r'];js=d['exam']|{j for j in r['final'].values() if j>=0}
  # Empty set means every arm retained the identical original and there is no registered forecast to judge.
  E.stage='independent';r['future']=[d['trip'](t,sorted(js)) for t in range(4,12)] if js else []
 return cases,blocks
def worker(a):
 i,out,wire=a;c,S,lib,ip,e,l,md,head,L,prev=world(i,out,wire);M=Actor(P/'fit1'/'actor.npz');cum=Counter();ct=Counter();started=time.monotonic()
 for w in range(1 if wire else 10):
  Z,_,dp,up,aux=S.panel('blind',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];ref,_=ev.V.public_rule(z,lib[k],ip[k]);E=Board(S,c,k,z,ref,'blind',w,e[k],l[k],f)
    cases,blocks=prep(E,L[k],z,prev[k],rng(i,k,w,wire,1061),rng(i,k,w,wire,84407),md[k],head,M);dump(dp/(k+'_cases.json'),cases);dump(dp/(k+'_blocks.json'),blocks);cum.update(E.ct);ct.update(ordinary=len(cases),eligible=sum('q'in r for r in cases),failed=sum(bool(r['failed']) for r in cases),blocks=len(blocks))
  dump(dp/'usage413.json',dict(upstream=up,aux=aux))
 return dict(i=i,physical=cum,counts=ct,seconds=time.monotonic()-started)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';assert sys.argv[1] in ('wire','formal')
 out=P/('wire1' if wire else 'blind1');out.mkdir();(out/'capture').mkdir()
 f=P/'fit1'/'actor.npz';assert sha(f)==read(f.parent/'exit.json')['freeze'];ids=[0] if wire else list(range(8))
 if not wire:assert read(P/'wire1'/'audit.json')['complete']
 st=time.monotonic();dump(out/'start.json',dict(wire=wire,ids=ids,freeze=sha(f),hashes={n:sha(P/n) for n in ('PROTOCOL.md','MODEL.md','common413.py','actor413.py','run413.py','fit413.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rows=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-st,workers=rows));print([x['counts'] for x in rows],flush=True)

