from engine464 import *
from calibrate464 import collect
from concurrent.futures import ProcessPoolExecutor
import audit464
FILES=['PROTOCOL.md','METHOD.md','env464.py','fit464.py','agent464.py','engine464.py','calibrate464.py','main464.py','audit464.py','library.json','model.json','training_design.json','voi_model.json','manifest.json']
def freeze(name,files):
 dep={}
 for m in list(sys.modules.values()):
  f=getattr(m,'__file__',None)
  if f:
   p=Path(f).resolve()
   if p.suffix=='.py' and p.is_relative_to(HERE.parents[2]) and not p.is_relative_to(HERE):
    dep[p.relative_to(HERE.parents[2]).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
 put(name,dict(files={f:sha(f) for f in files},native=dep))
def lockname(s):return 'lock.json' if s.startswith('formal') else 'stage1_freeze.json'
def seal(s):
 audit464.auditlock(lockname(s));rr=roots(s);args=[(s,i//8,rr[i:i+8]) for i in range(0,len(rr),8)]
 with ProcessPoolExecutor(4) as p:names=list(p.map(flow if s=='formal_flow' else panel,args))
 put(s+'_seal.json',dict(lock=sha(lockname(s)),parts=[dict(name=n,commit=sha(n+'.json'),log=sha(n+'.jsonl')) for n in names]))
def gradepart(args):
 s,part=args;n=part['name'];assert sha(n+'.json')==part['commit'] and sha(n+'.jsonl')==part['log']
 if s.startswith('formal'):
  assert rd('formal_open.json')['seals']=={k:sha(k+'_seal.json') for k in ('formal_causal','formal_flow')}
 rr=[]
 for row in rd(n+'.json')['rows']:
  r,e=row['root'],row['e']
  law=schedule(r,'s',7,.225 if r-roots(s)[0]<80 else .4)[e] if s=='formal_flow' else schedule(r,'pair')[('1','A','B').index(e)]
  rr.append([r,e,grades(r,e,law,8000,32,True)])
 put(n+'_grade.json',dict(seal=sha(s+'_seal.json'),rows=rr));return n,sha(n+'_grade.json')
def grade(s):
 with ProcessPoolExecutor(4) as p:h=dict(p.map(gradepart,[(s,part) for part in rd(s+'_seal.json')['parts']]))
 put(s+'_grades.json',dict(seal=sha(s+'_seal.json'),grades=h))
def wiring():
 B=base();out=[]
 for r in roots('wire'):
  law=schedule(r,'pair')[0];raw=oracle(r,'1',law);M,a,qs=broker(r);x=context(obsrole(r,'1',law,True,B.rules,True));rev=list(reversed(a));M2,_,q2=broker(r,rev)
  actor=Agent(M,x,None,slopes());shadow=Agent(M,x,None,slopes());alt=Agent(M2,x,None,slopes());p=actor.plan(0);q=p['q']
  assert not hasattr(M,'rules') and set(vars(M))=={'I','z','nb','x','globalT','U','P','O','q'}
  assert np.array_equal(M.U[:,np.argsort(a)],M2.U[:,np.argsort(rev)]) and a[p['pre']]==rev[alt.plan(0)['pre']] and abs(p['gross']-alt.plan(0)['gross'])<1e-12
  pre=dig([p,actor.bs,actor.ww]);assert pre==dig([shadow.plan(0),shadow.bs,shadow.ww])
  receipt=job(r,'1',law,0,qs[q],True);actor.accept(q,receipt['symbol']);alt.accept(q2.index(qs[q]),receipt['symbol'])
  assert a[actor.dec()]==rev[alt.dec()] and np.allclose(actor.b,alt.b) and not shadow.h and pre==dig([shadow.plan(0),shadow.bs,shadow.ww])
  hits=[]
  for t in range(8):
   sp=spec(r,'1',t,law);counts=[]
   for k in B.rules[1:]:
    v=w.rr(sp,r,k,True);assert v==w.rr(sp,r,k);counts.append(len(v['hits']))
   hits.append(counts)
  out.append(dict(root=r,oracle_equal=True,base=raw,handle_test=True,prehash=pre,shared=True,invisible=True,counts=hits,map=a,inc=role(r,len(a)),symbol=receipt))
 assert np.all(np.any(np.array([v['counts'] for v in out])>=2,axis=(0,1)));put('wiring.json',out)
def bundle():
 a=audit464.result();files=sorted(p.name for p in HERE.glob('*.json') if p.name!='RESULTS.json')
 put('RESULTS.json',dict(audit=a,files={n:rd(n) for n in files},hashes={n:sha(n) for n in files},journal_hashes={p.name:sha(p.name) for p in HERE.glob('*.jsonl')}))
def main():
 cmd=sys.argv[1]
 if cmd=='freeze':
  put('manifest.json',dict(roots={s:roots(s) for s in SPLITS},stage1_draws=4096,formal_causal=256,formal_flows=160,fees=.012,delta=[-1,0,1],weights=[.25,.5,.25]))
  freeze('stage1_freeze.json',FILES)
 if cmd=='diagnose':
  audit464.auditlock('stage1_freeze.json');wiring();put('voi_check.json',collect('voi_check',slopes()))
  seal('diagnosis');grade('diagnosis');g=audit464.gate();put('stage1_gate.json',g)
  print(js(g),flush=True)
  if not g['go']:bundle()
 if cmd=='formal':
  audit464.auditlock('stage1_freeze.json');g=audit464.gate()
  if g!=rd('stage1_gate.json') or not g['go']:raise SystemExit('STOP: stage 1 did not authorize formal opening')
  freeze('lock.json',FILES+['stage1_freeze.json','stage1_gate.json','voi_check.json','wiring.json','diagnosis_seal.json','diagnosis_grades.json'])
  seal('formal_causal');seal('formal_flow')
  put('formal_open.json',dict(lock=sha('lock.json'),seals={s:sha(s+'_seal.json') for s in ('formal_causal','formal_flow')}))
  grade('formal_causal');grade('formal_flow');bundle()
if __name__=='__main__':main()

