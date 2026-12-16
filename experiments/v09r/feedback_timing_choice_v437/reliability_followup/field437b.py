from newworld437b import *
from concurrent.futures import ProcessPoolExecutor
import copy
def policies(s,al,be):
 alt=copy.copy(s);alt.L=s.L.copy();set_reliability(alt,al,be);oldscore=s.score();newscore=alt.score();iq=s.best(oldscore,'ratio');nq=alt.best(newscore,'ratio');qs={'old':iq,'read_only':iq,'read_and_choose':nq,'masked':nq};model={'old':s,'read_only':alt,'read_and_choose':alt,'masked':alt,'ordinary':s};tix={}
 for a,k in qs.items():tix[a]=model[a].question(k,oldscore['focus'])
 return qs,model,tix
def ask(q,j,bank,k,al,be,note,ct):
 s=bank.scene(q['x'],k);d,plan=s.initial();v0=bare(s);note('case',[q,[j.raw(0),j.raw(1)],d,v0],True)
 l,h,m,base=pair(j,10,d);s.first(d,m);qs,models,tix=policies(s,al,be);t=q['r'][d//2][0];qs['ordinary']=PR+v0-1;need=set(qs.values())
 note('issue',dict(m=m,prefix=[l.proof(),h.proof()],base=base,q=qs,ticket=tix),True)
 z={};price={};tot=base;ct['live_prefix_paths']+=2
 for jj,dt in enumerate(LAGS):
  ii=[ix for ix in need if ix<WAIT and ix//9==jj]
  if not ii:continue
  val,tot=later(l,h,t,dt);note('paid_wait',[dt,l.proof(),h.proof()],True)
  for ix in ii:z[ix]=val[ix%9];price[ix]=tot-base
 ct['live_prefix_steps']+=tot
 for ix in sorted(need):
  if ix<WAIT:continue
  if ix<PR:ed=EDGEQ[ix-SW];z[ix]=j.trial(11,ed)//12;controls=ED[ed]
  else:v=ix-PR+1;z[ix]=j.confirm(11,v);controls=(0,v)
  price[ix]=j.cost(11,controls)
 note('paid_new',[j.raw(11),z,price]);states={};nom={};p={}
 for nm in NAMES:
  mo=models[nm];iq=qs[nm]
  wa,nn=mo.update(mo.prior,mo.nn,v0,z[iq]) if nm=='ordinary' else mo.observe(iq,z[iq],nm=='masked')
  states[nm]=(wa,nn);nom[nm]=mo.nominate(wa,nn)[0];p[nm]=(mo.forecast(wa,nn)@EYE).tolist()
 note('nominate',[nom,p],True);c={v:j.confirm(12,v) for v in set(nom.values())};note('confirmation',[j.raw(12),c]);out={}
 for nm in NAMES:
  iq=qs[nm];v=nom[nm];mo=models[nm];w,n=states[nm];w,n=mo.update(w,n,v,c[v]);out[nm]=dict(act=mo.leave(w,n,v),p=(mo.forecast(w,n)@EYE).tolist(),steps=price[iq]+j.cost(12,(0,v))+(0 if nm=='ordinary' else base))
 note('keep',out,True)
 for t in range(40,88):
  ed,cy=j.factorial(t);note('held',[j.raw(t),ed,cy])
 note('end',q['root'])
def worker(i):
 bank,k=frozen();pars=rd(HERE/'strength.json');o=HERE/'field';p=o/f'run_{i}.jsonl.gz';ct=Counter()
 with gzip.open(p,'xt',encoding='utf8',compresslevel=1) as fp:
  def note(t,v,flush=False):
   fp.write(enc([t,v])+'\n')
   if flush:fp.flush()
  for q,j in cases(i,'blind',o,ct):ask(q,j,bank,k,pars['alpha'],pars['beta'],note,ct)
 res=dict(i=i,n=ct['enrolled'],counts=ct,sha=dig(p));wr(o/f'exit_{i}.json',res);return res
if __name__=='__main__':
 o=HERE/'field';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),seed=SEED,start=START,code={n:dig(HERE/n) for n in ('field437b.py','newworld437b.py','common437b.py','PROTOCOL.md')},strength=dig(HERE/'strength.json')))
 with ProcessPoolExecutor(8) as pp:res=list(pp.map(worker,range(8)))
 wr(o/'done.json',dict(utc=time.time(),workers=res));print([r['n'] for r in res],flush=True)

