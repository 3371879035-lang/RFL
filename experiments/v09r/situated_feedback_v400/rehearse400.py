from plant400 import V,Session,prep,pub,put
from hypotheses400 import Library,psi,matches,choose,filt,voi,j,P,util,means
from types import SimpleNamespace
from dataclasses import replace
from random import Random
import numpy as np,json,gzip,io,time,argparse,hashlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
TAUS=np.array([.25,1,4,16,1.e12]);ROLES=['adaptive','fixed','foreign','fixed_foreign','foreign_then_local','random','confirm_only']
class Kernel:
 def __init__(self):self.T=np.ones((5,5))+.8*np.eye(5);self.err=np.zeros(5);self.n=0
 def state(self):return self.T/self.T.sum(1)[:,None],float(TAUS[self.err.argmin()] if self.n else 1.)
 def learn(self,opts,ground):
  # Between independent real future shocks in already finished practice families, not against this family's unseen deployment.
  for a in range(ground.shape[1]):
   for t in range(ground.shape[0]-1):self.T[ground[t,a]+2,ground[t+1,a]+2]+=1
  for tau,slot in zip(TAUS,range(len(TAUS))):
   for p,obs in opts:
    v=direct(p,obs,tau);self.err[slot]+=np.sum((v-ground.mean(0))**2)
  self.n+=len(opts)
def direct(p,obs,tau):
 cnt=np.zeros(len(p));s=np.zeros(len(p))
 for ix,val in obs:cnt[ix]+=1;s[ix]+=val
 return (p*tau+s)/(tau+cnt)
class TapeSource:
 def __init__(self,src,root,spec):self.src=src;self.root=root;self.spec=spec
 def native_args(self,root):
  assert root==self.root;args=self.src.native_args(root);return (self.spec,*args[1:])
class Board:
 def __init__(self,W,k,z,b,stream,raw,C,ph,pan,i,lib):
  self.src=W.st.s;self.k=k;self.z=z;self.b=b;self.raw=raw;self.C=C;self.ph=ph;self.pan=pan;self.i=i;self.lib=lib;self.w={};self.cache={};self.count=Counter();self.serial=0;self.stage='pairing'
 def note(self,*v):V.write(self.raw,[self.k,self.stage,*v])
 def world(self,h,tape):
  key=h,tape
  if key in self.w:return self.w[key]
  r=int(self.z['ids'][h]);s=self.src.s.arena;C=self.C;n=C['phases'][self.ph]//6;reg=next(q for side in (0,1) for v,q in enumerate(('A','B','C')) if C['starts'][self.ph]+side*C['side']+v*C['stride']+self.pan*n<=r<C['starts'][self.ph]+side*C['side']+v*C['stride']+(self.pan+1)*n)
  getplant=type(s).__mro__[-2].allocate.__globals__['plant'];original=s.specs[r];assert getplant(s.seed,r,reg).disturbances==original.disturbances
  rr=Random(s.seed*1000003+r);inlet=max(-1,min(3,{'A':-1,'B':2,'C':0}[reg]+rr.choice((-2,-1,0,0,1,2))))
  rg=Random((C['seed']+113*self.i)*100000000000000003+r*104729+int(tape)*13007);alt=tuple((rg.randrange(5)<(3 if inlet<=0 else 1),rg.randrange(5)<max(1,inlet),rg.randrange(8)==0) for _ in range(len(original.disturbances)-4))
  spec=replace(original,disturbances=(*original.disturbances[:4],*alt));ctx=SimpleNamespace(st=SimpleNamespace(s=TapeSource(self.src,r,spec)));self.w[key]=ctx;self.note('tape_registered',h,r,tape,hashlib.sha256(repr(spec.disturbances).encode()).hexdigest());return ctx
 def play(self,h,tape,pid):
  ky=h,tape,pid
  if ky in self.cache:return self.cache[ky]
  W=self.world(h,tape);z=self.z;rt=int(z['ids'][h]);b=int(self.b[h]);g=int(z['g'][h])
  if pid==-2:
   out=io.StringIO();rc=V.Native(W,out).run(self.k,z,h,'reference','reference')[0];last=json.loads(out.getvalue().splitlines()[-1]);assert last[0]=='finished' and last[7]==rc['bit'];end,tr,req=rc['bit'],last[8],last[9];req=[*req,*[lv[1] for lv in tr[len(req):]]];e=req[4] if len(req)>4 else -1;choice=None
  else:
   r=None if pid<0 else self.lib.rule[pid];e=b if r is None else r['e'];assert z['legal'][h,e];s=Session(W,z,h,e);x=prep(z['x'][h],b,g,z['legal'][h]);choice=None
   while s.e.live:
    t=len(s.sub);o=s.ob();a=o[9]
    if r is not None and r['a']>=0 and choice is None and matches(r,psi(x,e,t,o,s.sub,s.did,s.o4)):
     a=int(r['a']);choice=[t,a];self.note('issue',h,rt,tape,pid,t,o,a)
    s.send(t,a,o)
   d=s.e.finish();end,tr,req=int(d.result),pub(d),s.sub;assert s.did==[a[2] for a in tr]
  self.serial+=1;sid=self.serial;self.note('finished',sid,h,rt,tape,pid,e,choice,end,tr,req);self.cache[ky]=(sid,end,len(tr),choice);self.count.update(paths=1,steps=len(tr),reference=int(pid==-2));return self.cache[ky]
 def ask(self,h,tape,p):
  ref=self.play(h,tape,-2);base=self.play(h,tape,-1);act=self.play(h,tape,p);g=int(self.z['g'][h]);return dict(ref=ref[0],base=base[0],action=act[0],delta=util(ref[1],act[1],g)-util(ref[1],base[1],g),steps=ref[2]+base[2]+act[2])
def select(m,T,tau,payout,role,rand,board,root,foreign):
 w0=m['w'];H=m['H'];ids=m['ids'];w=w0.copy();observed=[];seq=[];old=[];which=foreign if role in ('foreign','fixed_foreign','foreign_then_local') else root
 for t in range(2):
  if role=='random':q=int(rand[t])
  else:q=choose(w0 if role in ('fixed','fixed_foreign','confirm_only') else w,H,old,T)
  board.note('question',role,root,which,t,q,ids[q],list(old));y=board.ask(which,t,ids[q]);old.append(q);seq.append(y);observed.append((q,y['delta']))
  if role!='confirm_only':w=filt(w,H,q,y['delta'],T)
 mu=w@H;obs=observed if role!='confirm_only' else [];v=direct(mu,obs,tau);nom=int(np.argmax(v));before=nom if v[nom]>1e-10 else -1;loc=foreign if role in ('foreign','fixed_foreign') else root
 board.note('nominate_whole',role,root,loc,nom,ids[nom],before,v.tolist());confirm=board.ask(loc,2,ids[nom]);ww=filt(w,H,nom,confirm['delta'],T);mc=ww@H;po=direct(mc,obs+[(nom,confirm['delta'])],tau);final=nom if po[nom]>1e-10 else -1;board.note('retain',role,root,nom,final,confirm['delta'],float(po[nom]))
 return dict(where=which,confirm_where=loc,questions=old,raw=seq,obs=observed,pred_hist=mu,pred=v,nom=nom,before=before,confirm=confirm,post_hist=mc,post=po,final=final,logical_steps=sum(a['steps'] for a in seq)+confirm['steps'])
def one(args):
 i,C,r=args;W=V.World(i,C,r);home=W.d;lib=Library();laws=j(V.LAST/'app1'/str(i)/'library.json');ip={k:V.init394(i,k)['augmented'] for k in ['U','T']};kern={k:Kernel() for k in ip};full=Counter()
 for ph,jj in [(p,a) for p,n in [('practice',C['practice_panels']),('blind',C['blind_panels'])] for a in range(n)]:
  Z,_,d,up,co=W.panel(ph,jj,C['pool']);ca=Counter({'up/'+n:int(v) for n,v in up.items()});ca.update(co)
  with gzip.open(d/'family_paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in ip:
    z=Z[k];b,_=V.public_rule(z,laws[k],ip[k]);legal=z['legal'];g=z['g'];board=Board(W,k,z,b,None,f,C,ph,jj,i,lib);T,tau=kern[k].state();rng=np.random.default_rng(C['seed']+i*337+int(k=='T')*211+jj*97+8993*(ph=='blind'))
    arr=rng.permutation(np.flatnonzero(z['reach']));A,F=np.array_split(arr,2);pairs=[]
    for X,Y in zip(np.array_split(A,C['tickets']),np.array_split(F,C['tickets'])):
     choices=[(int(h),int(t)) for h in X for t in Y if g[h]==g[t] and b[h]==b[t] and (legal[h]&legal[t]).sum()>=2]
     if not choices:choices=[(int(h),int(t)) for h in X for t in Y if g[h]==g[t] and b[h]==b[t]]
     if choices:pairs.append(choices[int(rng.integers(len(choices)))])
    put(d/(k+'_families.json'),dict(roots=z['ids'],b=b,g=g,legal=legal,pairs=pairs,transition=T,tau=tau,prior_calibrations=kern[k].n));all0=[]
    for h,other in pairs:
     board.stage='design';x=prep(z['x'][h],b[h],g[h],legal[h]);m=lib.menu(x,np.flatnonzero(legal[h]&legal[other]),None);ids=m['ids'];H=m['H'];w=m['w'];mu=w@H;hist=int(mu.argmax()) if max(mu)>1e-10 else -1;rand=list(map(int,rng.permutation(len(ids))[:2]));board.note('menu',h,other,ids,mu.tolist(),hist,rand)
     board.stage='investigation';pr={role:select(m,T,tau,None,role,rand,board,h,other) for role in ROLES};take=dict(native=-1,history=hist,historical_best=int(mu.argmax()))
     for role,obj in pr.items():take[role]=obj['final'];take[role+'_before_confirm']=obj['before'];take[role+'_force_nom']=obj['nom']
     # A manually specified "just copy this lucky result" is a comparator, never the mechanism's privileged label.
     aa=pr['adaptive'];take['copy_confirmation']=aa['nom'] if aa['confirm']['delta']>0 else -1
     board.stage='sealed';board.note('locked_before_futures',h,take);Y=[];recs=[];n=C['held_tapes'] if ph=='blind' else min(4,C['held_tapes'])
     for t in range(3,3+n):
      board.stage='future';receipts=[board.ask(h,t,pi) for pi in ids];Y.append([a['delta'] for a in receipts]);recs.append(receipts)
     Y=np.asarray(Y,int);all0.append(dict(h=h,foreign=other,early=m['e'],ids=ids,prior=mu,weights=w,indices=m['root'],hist_sources=m['source'],matrix=H,hist_choice=hist,experiment=pr,locked=take,ground=Y,receipts=recs))
     if ph=='practice':kern[k].learn([(p['pred_hist'],p['obs']) for mode,p in pr.items() if mode in ('adaptive','fixed','random')],Y)
    put(d/(k+'_all.json'),all0);ca.update(board.count)
  put(d/'cost.json',dict(counts=ca));full.update(ca)
 put(home/'end.json',dict(cost=full,kernels={k:dict(counts=o.T,errors=o.err,n=o.n) for k,o in kern.items()}));return i
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;C=j(P/'run2/start.json')['cfg'];C.update(j(P/'rehearsal_contract.json'));r=P/('family_wire1' if w else 'family1');r.mkdir()
 if w:C.update(sources=[3],workers=1,starts=C['wire_starts'],pool=40,tickets=2,practice_panels=1,blind_panels=1,held_tapes=C['wire_held'])
 put(r/'start.json',dict(cfg=C,sha={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in ('rehearse400.py','hypotheses400.py','rehearsal_contract.json','library1/rules.json')}));ok=False;t=time.monotonic()
 try:
  with ProcessPoolExecutor(max_workers=C['workers']) as pool:
   for i in pool.map(one,[(i,C,r) for i in C['sources']]):print('finished',i,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,wall_seconds=time.monotonic()-t))
if __name__=='__main__':main()
