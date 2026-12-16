from learn438b import context
from data438 import *
from initiative438 import load_forest,predict,report_one
def ownraw(j,t,masks):
 z=j.raw(t);return dict(t=t,ref=z['ref'],ctrl={k:z['ctrl'][k] for k in masks})
def run_route(q,j,s,d,vp,which,t,cal,pre,note):
 note('buy_route',[t,which],True)
 if which=='D':
  lo,hi,m,base=pair(j,t,d);s.first(d,m);iq=s.best(s.score(),'ratio');set_reliability(s,*cal);sg=m%5;joint=np.array(pre['diag_joint']);evid=joint[sg]
  note('first',[m,base,lo.proof(),hi.proof(),(evid/evid.sum()).tolist() if evid.sum() else None],True);note('question',[iq,s.question(iq,s.nominate(s.w,s.nn)[0])],True)
  if iq<WAIT:
   dt=LAGS[iq//9];zz,tot=later(lo,hi,q['r'][d//2][0],dt);z=zz[iq%9];extra=tot-base;note('wait',[dt,lo.proof(),hi.proof(),z,extra],True)
  else:
   if iq<PR:ed=EDGEQ[iq-SW];masks=ED[ed];z=j.trial(t+1,ed)//12
   else:v=iq-PR+1;masks=(0,v);z=j.confirm(t+1,v)
   extra=j.cost(t+1,masks);note('practice',[ownraw(j,t+1,masks),z,extra,None],True)
  w,n=s.observe(iq,z)
 else:
  iq=PR+vp-1;base=0;note('question',[iq,None],True);z=j.confirm(t+1,vp);extra=j.cost(t+1,(0,vp));sg=int(EFFECT[z]);evid=np.asarray(pre['practice_joint'])[sg]
  note('practice',[ownraw(j,t+1,(0,vp)),z,extra,(evid/evid.sum()).tolist() if evid.sum() else None],True);w,n=s.update(s.prior,s.nn,vp,z)
 nom=s.nominate(w,n)[0];note('nominate',[nom,(s.forecast(w,n)@EYE).tolist()],True)
 y=j.confirm(t+2,nom);cc=j.cost(t+2,(0,nom));ww,nn=s.update(w,n,nom,y);act=s.leave(ww,nn,nom)
 note('confirm',[ownraw(j,t+2,(0,nom)),y,cc]);note('locked',dict(which=which,t=t,act=act,nom=nom,confirm=y,steps=base+extra+cc,q=iq,z=z,first=sg),True)
def worker(i):
 bank,k=frozen();forest,dep,rho=load_forest();re=rd(S/'strength.json');cal=(re['alpha'],re['beta']);o=H/'field';ct=Counter();f=o/f'run_{i}.jsonl.gz'
 with gzip.open(f,'xt',encoding='utf8',compresslevel=1) as fp:
  def note(a,z,flush=False):
   fp.write(enc([a,z])+'\n')
   if flush:fp.flush()
  for q,j in cases(i,'blind',o,ct):
   s,d,vp,x=context(q,bank,k);pre=report_one(predict(forest,x[None,:],dep,rho)[0]);a='D' if pre['adv']>0 else 'P';bb='P' if a=='D' else 'D'
   note('start',[q,[j.raw(0),j.raw(1)],d,vp,a,pre],True);ct['D_starts']+=a=='D'
   for t in (10,16):
    for which in (a,bb):
     run_route(q,j,s,d,vp,which,t,cal,pre,note)
   for t in range(40,88):
    ed,c=j.factorial(t);note('held',[j.raw(t),ed,c])
   note('end',q['root'])
 o1=dict(i=i,n=ct['enrolled'],counts=ct,sha=dig(f));wr(o/f'exit_{i}.json',o1);return o1
if __name__=='__main__':
 o=H/'field';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),seed=SEED,start=START,windows=WINDOW,lock=dig(H/'fit'/'lock.json'),input={n:dig(H/n) for n in ('PROTOCOL.md','data438.py','learn438b.py','initiative438.py','field438.py')},inner=dig(S/'strength.json'),pair_tapes=[10,16],hold=[40,87],shuffling='each i/k/w sorted h, permute bits with NumPy PCG64 seed 43800701+i*491+w*29+(k==T)*1877; also report exact mean of all within-block shuffles'))
 with ProcessPoolExecutor(8) as pp:r=list(pp.map(worker,range(8)))
 wr(o/'done.json',dict(utc=time.time(),workers=r));print([z['n'] for z in r],flush=True)

