from task436 import *
from actor436 import Model
from concurrent.futures import ProcessPoolExecutor
BR=('active','random','context_blind','masked','type_only','ordinary','repeat')
DIAG=BR[:5]
def frozen():
 o=HOME/'fit';f=rd(o/'done.json');cal=rd(o/'calibration.json');pp=[o/v['file'] for v in f['selected']];assert [dig(p) for p in pp]==cal['weights']==[v['sha'] for v in f['selected']];return Model(pp),(np.inf if cal['selected'] is None else float(cal['selected'])),cal
def coin(q):
 k0=enc([q['i'],q['w'],q['k'],q['h'],'random-pair-436']);return int.from_bytes(hashlib.blake2s(k0.encode(),digest_size=4).digest(),'little')
def record(w,n,pr):return dict(w=w.tolist(),n=n.tolist(),p=pr.tolist())
def experiment(q,j,model,kappa,note):
 g=q['g'];w,ticket=model.start(q['x']);d=ticket['d'];low,high=ED[d];note('scene_and_ties',dict(meta=q,ties=[j.raw(t) for t in (0,1)]));note('choose_intervention_before_scouts',ticket,True)
 scouts=[j.run(t,low) for t in range(8,13)];S=np.array([ctx(v,q['r'],d) for v in scouts],'f2').astype('f8');qa,L,(hA,hR)=model.ask(w,d,S,coin(q));qa['scouts']=S.tolist();note('five_lower_scouts',dict(low=low,records=scouts));note('hypotheses_sealed_before_any_upper',qa,True)
 ds=qa['chosen']['pair'];dr=qa['random']['pair'];used=sorted(set(ds+dr));Z={ix:j.trial(8+ix,d) for ix in used};note('actual_local_feedback',dict(z=Z,raw=[j.raw(8+ix) for ix in used]))
 states={};pros={};pc={}
 def nom(a,wa,nn,kk):
  states[a]=(wa,nn,kk);pr=model.forecast(wa,nn,kk);b=model.nom(wa,nn,kk);pros[a]=dict(v=b,after=record(wa,nn,pr));return b
 for a in DIAG:
  pair=dr if a=='random' else ds;wa=model.read(w,d,pair,Z,L,S,a);kk=np.inf if a=='type_only' else kappa;nom(a,wa,model.store(),kk)
  cost=sum(len(v['tr']) for v in scouts)+sum(j.ref(8+x)['steps']+len(j.run(8+x,high)['tr']) for x in pair)
  fail=sum(not(v['bit']&g) for v in scouts)+sum(not(j.run(8+x,high)['bit']&g) for x in pair)
  pc[a]=[int(cost),int(fail),7]
 wa=w.copy();nn=model.store();plain=0;pc['ordinary']=[0,0,0];pc['repeat']=[0,0,0]
 for t in (13,14,15):
  b=model.nom(wa,nn,kappa);note('ordinary_nom_before_receipt',[t,b,3]);cc={v:j.confirm(t,v) for v in sorted({b,3})};note('ordinary_paid',[j.raw(t),cc]);wa,nn=model.practice(wa,nn,kappa,b,cc[b]);plain+=int(V[cc[3]])
  for a,v in [('ordinary',b),('repeat',3)]:
   pc[a][0]+=j.cost(t,(0,v));pc[a][1]+=sum(not(j.run(t,s)['bit']&g) for s in (0,v));pc[a][2]+=2
 nom('ordinary',wa,nn,kappa);pros['repeat']=dict(v=3,after=None);note('nominated_wholes_before_check',[pros,plain],True)
 cs={v:j.confirm(16,v) for v in sorted({s['v'] for s in pros.values()})};note('actual_whole_test',[j.raw(16),cs]);locks={}
 for a in BR:
  v=pros[a]['v'];steps=j.cost(16,(0,v));fails=sum(not(j.run(16,s)['bit']&g) for s in (0,v))
  if a=='repeat':act=3 if plain+int(V[cs[3]])>0 else 0;end=None
  else:
   wa,nn,kk=states[a];wa,nn=model.practice(wa,nn,kk,v,cs[v]);act=model.choose(wa,nn,kk,v);end=record(wa,nn,model.forecast(wa,nn,kk))
  locks[a]=dict(act=act,after=end,price=[pc[a][0],steps],failed=pc[a][1]+int(fails),played=pc[a][2]+2)
 note('locked_before_independent_trials',locks,True)
 for t in range(40,88):
  z,c=j.factorial(t);note('independent',[j.raw(t),z,c])
 note('end',q['root'])
def worker(i):
 o=HOME/'field';m,k,cal=frozen();counts=Counter();p=o/f'run_{i}.jsonl.gz';t0=time.monotonic()
 with gzip.open(p,'xt',encoding='utf8',compresslevel=1) as fp:
  def note(kind,z,flush=False):
   fp.write(enc([kind,z])+'\n')
   if flush:fp.flush()
  note('weights',[cal['weights'],cal['selected']])
  for q,j in cases(i,'blind',o,counts):experiment(q,j,m,k,note)
 r=dict(i=i,sha=dig(p),counts=counts,seconds=time.monotonic()-t0);wr(o/f'exit_{i}.json',r);return r
if __name__=='__main__':
 while not (HOME/'fit'/'calibration.json').exists():time.sleep(2)
 o=HOME/'field';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(complete=False,starts=ST,seed=SEED,windows=W,code={q:dig(HOME/q) for q in ('field436.py','task436.py','actor436.py','PROTOCOL.md','MATH.md')},fit=dig(HOME/'fit'/'done.json'),calibration=dig(HOME/'fit'/'calibration.json')))
 with ProcessPoolExecutor(8) as pp:rr=list(pp.map(worker,range(8)))
 wr(o/'done.json',dict(complete=True,workers=rr));print([(r['i'],r['counts']['enrolled']) for r in rr],flush=True)

