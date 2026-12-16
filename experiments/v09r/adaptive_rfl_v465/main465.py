from engine465 import *
from calibrate465 import collect
from concurrent.futures import ProcessPoolExecutor
import audit465
from datetime import datetime,timezone
def now():return datetime.now(timezone.utc).isoformat()
FILES=['PROTOCOL.md','METHOD.md','env465.py','fit465.py','agent465.py','engine465.py','calibrate465.py','main465.py','audit465.py','library.json','model.json','training_design.json','voi_model.json','manifest.json']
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
 audit465.auditlock(lockname(s));rr=roots(s);args=[(s,i//8,rr[i:i+8]) for i in range(0,len(rr),8)]
 with ProcessPoolExecutor(8) as p:names=list(p.map(flow if s=='formal_flow' else panel,args))
 put(s+'_seal.json',dict(sealed_utc=now(),lock=sha(lockname(s)),parts=[dict(name=n,commit=sha(n+'.json'),log=sha(n+'.jsonl')) for n in names]))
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
 with ProcessPoolExecutor(8) as p:h=dict(p.map(gradepart,[(s,part) for part in rd(s+'_seal.json')['parts']]))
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
def main():
 cmd=sys.argv[1]
 if cmd=='lock':
  wire=rd('wiring.json');assert len(wire)==4 and all(all(r[k] for k in ('oracle_equal','shared','handle_test','invisible')) for r in wire)
  cal=audit465.validation();assert all(r['n']>0 and np.isfinite(r['bias']) for r in cal['stages'])
  put('preflight.json',dict(wiring=4,calibration=cal,at=now()))
  put('manifest.json',dict(roots={s:roots(s) for s in SPLITS},fee=FEE,edge=1/16,delta=[-1,0,1],weights=[.25,.5,.25],future=list(range(8000,8032)),formal_flow_rates=[.225,.40],flow_length=7))
  freeze('lock.json',FILES+['analysis465.py','wiring.json','voi_check.json','preflight.json'])
 elif cmd=='commit':
  assert not (HERE/'formal_open.json').exists()
  seal('formal_causal');seal('formal_flow')
 elif cmd=='open':
  audit465.auditlock('lock.json')
  ss=('formal_causal','formal_flow')
  for s in ss:
   v=rd(s+'_seal.json');assert v['lock']==sha('lock.json') and len(v['parts'])*8==len(roots(s))
   for pt in v['parts']:assert sha(pt['name']+'.json')==pt['commit'] and sha(pt['name']+'.jsonl')==pt['log']
  assert not list(HERE.glob('formal_*_grade.json'))
  put('formal_open.json',dict(opened_utc=now(),lock=sha('lock.json'),seals={s:sha(s+'_seal.json') for s in ss}))
  for s in ss:grade(s)
  a=audit465.result();ff=sorted(p.name for p in HERE.glob('*.json') if p.name!='RESULTS.json')
  put('RESULTS.json',dict(audit=a,files={n:rd(n) for n in ff},hashes={n:sha(n) for n in ff},journal_hashes={p.name:sha(p.name) for p in HERE.glob('*.jsonl')}))
if __name__=='__main__':main()
