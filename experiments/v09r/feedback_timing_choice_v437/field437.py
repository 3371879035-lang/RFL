from world437 import *
from actor437 import Bank,EYE,U,norm,mode
from live437 import pair,later
from concurrent.futures import ProcessPoolExecutor
BR=('active','masked','alive_only','earliest','random','uncosted','whole','wait_only','switch_only','ordinary','repeat')
def frozen():
 b=Bank();cal=rd(HOME/'fit'/'calibration.json');assert cal['training']==dig(HOME/'fit'/'trained.json');return b,(np.inf if cal['selected'] is None else float(cal['selected']))
def randq(q,s):
 rg=np.random.default_rng(int.from_bytes(hashlib.blake2s(enc([q['i'],q['k'],q['w'],q['h'],'route437']).encode(),digest_size=8).digest(),'little'));groups=[np.array([i for i,x in enumerate(s.legal) if x and mode(i)==n]) for n in ('wait','switch','whole')];groups=[v for v in groups if len(v)];return int(rg.choice(groups[rg.integers(len(groups))]))
def bare(s):
 w=s.prior;value=[];p=w@s.bank.np[s.nr]
 for v in (1,2,3):
  R=s.C[:,v-1];val=0.
  for y in range(9):
   prob=w@R[:,y]
   if prob==0:continue
   wa,nn=s.update(w,s.nn,v,y);val+=prob*s.nominate(wa,nn)[1].max()
  value.append(val)
 base=s.nominate(w,s.nn)[1].max();gain=np.maximum(np.array(value)-base,0)/p[2:];ixs=np.flatnonzero(np.isclose(gain,gain.max(),rtol=1e-13,atol=1e-14));return int(1+ixs[np.argmin(p[2:][ixs])])
def tickets(s,q):
 sc=s.score();ids=np.arange(Q);act=s.best(sc,'ratio');whole=s.best(sc,'ratio',ids>=PR);ww=s.best(sc,'ratio',ids<WAIT);sw=s.best(sc,'ratio',(ids>=SW)&(ids<PR));dec=dict(active=act,masked=act,alive_only=act,earliest=act%9 if act<WAIT else act,random=randq(q,s),uncosted=s.best(sc,'gain'),whole=whole,wait_only=whole if ww is None else ww,switch_only=sw)
 return dec,{str(k):s.question(k,sc['focus']) for k in sorted(set(dec.values()))},dict(gain=sc['gain'].tolist(),ratio=sc['ratio'].tolist(),prices=s.prices.tolist(),legal=s.legal.tolist(),base=float(sc['base']),focus=sc['focus'])
def run(q,j,b,k,ct,note):
 s=b.scene(q['x'],k);d,crit=s.initial();vbare=bare(s);rules=q['r'];t,fr,to=rules[d//2];note('root',dict(q=q,ties=[j.raw(i) for i in (0,1)]));note('first_issued',dict(d=d,choice_score=crit,bare=vbare),True)
 l,h,m,base=pair(j,10,d);ct['live_prefix_paths']+=2;note('first_receipt',[m,base,l.proof(),h.proof()]);s.first(d,m);dec,questions,sc=tickets(s,q);note('all_questions_before_reading',dict(dec=dec,questions=questions,score=sc),True)
 need=set(dec.values())|{PR+vbare-1,PR+2};zz={};pc={};npath={};waitlogs={};last=base
 for idl,lag in enumerate(LAGS):
  ids=[v for v in need if v<WAIT and v//SC==idl]
  if not ids:continue
  view,p=later(l,h,t,lag);last=p
  for v in ids:zz[v]=view[v%SC];pc[v]=p-base;npath[v]=0
  waitlogs[lag]=dict(l=l.proof(),h=h.proof(),steps=p)
 ct['live_prefix_steps']+=last
 for v in sorted(need):
  if v<WAIT:continue
  if v<PR:
   ed=EDGEQ[v-SW];zz[v]=int(j.trial(11,ed)//12);ls=ED[ed]
  else:
   g=v-PR+1;zz[v]=int(j.confirm(11,g));ls=(0,g)
  pc[v]=j.cost(11,ls);npath[v]=3
 note('bought',dict(wait=waitlogs,new=j.raw(11),z=zz,extra=pc))
 states={};nom={};fore={};sel={}
 for nm in BR:
  v=dec.get(nm,PR+vbare-1 if nm=='ordinary' else PR+2);sel[nm]=v
  if nm=='repeat':nom[nm]=3;continue
  if nm=='ordinary':w,n=s.update(s.prior,s.nn,vbare,zz[v])
  else:w,n=s.observe(v,zz[v],nm=='masked',nm=='alive_only')
  states[nm]=(w,n);nom[nm]=s.nominate(w,n)[0];fore[nm]=s.forecast(w,n).tolist()
 note('nominated_before_whole',dict(nom=nom,fore=fore),True)
 checks={v:j.confirm(12,v) for v in sorted(set(nom.values()))};note('independent_whole_bought',dict(c=checks,raw=j.raw(12)))
 lock={}
 for nm in BR:
  v=nom[nm];z=checks[v];iq=sel[nm];paid=(0 if nm in ('ordinary','repeat') else base)+pc[iq]+j.cost(12,(0,v))
  if nm=='repeat':act=v if U[zz[iq]]+U[z]>0 else 0;fp=None
  else:
   w,n=states[nm];wa,nn=s.update(w,n,v,z);fp=s.forecast(wa,nn).tolist();act=s.leave(wa,nn,v)
  lock[nm]=dict(act=act,p=fp,steps=int(paid),paths=(0 if nm in ('ordinary','repeat') else 2)+npath[iq]+3,nom=v)
 note('locked',lock,True)
 for tape in range(40,88):
  z,c=j.factorial(tape);note('held',[j.raw(tape),z,c])
 note('end',q['root'])
def worker(i):
 b,k=frozen();o=HOME/'field';ct=Counter();p=o/f'run_{i}.jsonl.gz';start=time.time()
 with gzip.open(p,'xt',encoding='utf8',compresslevel=1) as fp:
  def note(a,x,flush=False):
   fp.write(enc([a,x])+'\n')
   if flush:fp.flush()
  note('source',[i,k if np.isfinite(k) else None,[v['selected']['sha'] for v in b.fit['members']]])
  for q,j in cases(i,'blind',o,ct):run(q,j,b,k,ct,note)
 out=dict(i=i,counts=ct,sha=dig(p),wall=time.time()-start);wr(o/f'exit_{i}.json',out);return out
if __name__=='__main__':
 o=HOME/'field';o.mkdir();(o/'world').mkdir()
 wr(o/'start.json',dict(utc=time.time(),src={s:dig(HOME/s) for s in ('world437.py','live437.py','actor437.py','field437.py','PROTOCOL.md','MATH.md','PROCESS_CONTROLS.md')},split=dig(HOME/'fit'/'ready.json'),cal=dig(HOME/'fit'/'calibration.json'),wire=dig(HOME/'wire'/'done.json')))
 with ProcessPoolExecutor(8) as p:r=list(p.map(worker,range(8)))
 wr(o/'done.json',dict(complete=True,utc=time.time(),workers=r));print([a['counts']['enrolled'] for a in r],flush=True)

