from pathlib import Path
import sys,time,hashlib,pickle,json,gzip
from collections import Counter
P=Path(__file__).resolve().parent;A=P.parent/'inquiry_value_v402';sys.path.insert(0,str(A))
from native402 import Board,sameC,V,j,put,codes,canon,pid,sta,totalu,np
from actor402 import Agent
from process403 import Path as Reader,events,feature,signatures,M
from learner403 import Book
ROLES=('verified','same_scalar','other_history','solo_scalar','random_practice','random_facts','process_only','no_final_receipt')
def choose(W,x,menu):
 if W is None:return 0
 c=canon(menu);ix=np.flatnonzero(c==np.arange(7));return int(ix[np.argmax((x@W)[ix])])
def origin(E,h,ag,W):
 a=E.start(h);ep=ag.begin(E.z['x'][h],a['b'],a['g'],a['legal']);old=ep.menu.copy();x=sta(ep.pre);b=choose(W,x,old);ep.original=old[b];ep.menu=[ep.original,*old[1:]];return ep,x,old,b
def pay(E,h,t,m):
 rt=E.ref(h,t);end=[E.play(h,t,p) for p in m];g=E.start(h)['g'];Y=np.array([totalu(rt['bit'],b['bit'],g) for b in end],'b');H=np.stack([events(b,end[0]) for b in end]);return Y,H,[rt['sid'],*[b['sid'] for b in end]]
def test(E,L,ins,ep,ordinary,z,raw_old,oi,rng,practice,role_final):
 m=ep.menu;h=ordinary['h'];g=ordinary['g'];c=canon(m);B=ins.B;x=feature(ep,z,ins);G=signatures(m);loc=L.local(x,G);beta=L.beta();act={n:Reader(loc,B,L.cal,beta) for n in ROLES}
 randoms=[(int(rng.choice(B.ii)),int(rng.integers(M))) for _ in range(3)];sent=randoms[2];nr=[Reader(loc,B,L.cal,beta) for _ in range(1)];nr[0].step=1;anticipated=nr[0].issue(uniform=randoms[1])[:3]
 E.log('investigate',h,ordinary['root'],c,[int(r) for r in (loc.roots if not loc.empty else [])],randoms,anticipated,beta);Q=[];prev=None
 for t in (0,1):
  E.stage='commit_q'+str(t);qq={};out={};random=randoms[t]
  for n,aa in act.items():
   if n in ('same_scalar','other_history','no_final_receipt'):jj,cc,sg=qq['verified'][:3];pp=aa.forecast(jj,cc)
   elif n=='random_facts':jj,cc,sg=qq['random_practice'][:3];pp=aa.forecast(jj,cc);sg=int(1 if pp[1]>pp[3] else 3)
   else:
    mode='random' if n=='random_practice' else n;jj,cc,sg,pp=aa.issue(mode,random)
   qq[n]=(jj,cc,sg,pp);out[n]=dict(j=jj,c=cc,s=sg,prior=pp,transfer_pre=aa.forecast(*sent))
  E.log('questions',h,t,{n:[*q[:3],q[3]] for n,q in qq.items()});E.stage='execute_q'+str(t)
  ids,ref=E.slate(h,t,m,list(dict.fromkeys([0,*[v[0] for v in qq.values()]])));ev=E.play(h,t,m[0]);physical={s:events(E.play(h,t,m[s]),ev) for s in ids}
  for n,aa in act.items():
   jj,cc,sg,pp=qq[n];dy=ids[jj][0]-ids[0][0];fact=int(physical[jj][cc]);rb=fact;donor=None
   if n in ('same_scalar','solo_scalar','random_practice'):rb=None
   if n=='other_history':rb,donor=loc.other(jj,cc,dy,t)
   aa.read(jj,cc,dy,rb);p_now,mu=aa.nominate();out[n].update(receipt=[ref,ids[jj][1],ids[0][1]],dy=dy,observed=fact,used=rb,donor=donor,updated=aa.forecast(jj,cc),transfer_after=aa.forecast(*sent),provisional=p_now,expect=mu);E.log('revised',h,t,n,jj,cc,dy,fact,rb,donor,p_now,mu)
  Q.append(out)
 # All complete nominees locked before observing their independent physical confirmations.
 E.stage='nominate';nom={n:int(a.nominate()[0]) for n,a in act.items()};E.log('nom',h,nom)
 E.stage='complete_trials';ys,ref=E.slate(h,2,m,list(dict.fromkeys([0,*nom.values()])));keep={};confirm={};signed={};dy2={}
 for n,aa in act.items():
  jj=nom[n];dy=ys[jj][0]-ys[0][0];keep[n],signed[n]=aa.keep(jj,dy,read=n!='no_final_receipt');dy2[n]=dy;confirm[n]=[ref,ys[jj][1],ys[0][1]]
 E.log('lock',h,nom,confirm,dy2,keep,signed);E.stage='held';paid=[pay(E,h,t,m) for t in (3,4,5,6)];Y=np.stack([z[0] for z in paid]);H=np.stack([z[1] for z in paid]);held=Y.mean(0)
 for n in ROLES:
  d=held[keep[n]]-held[0]
  if E.ph=='trial':L.elect[n]=L.elect.get(n,0)+d
 if E.ph=='trial':L.elect['keep_original']=0
 aux=[];term=None
 if practice:
  E.stage='paid_tuition_after_lock';other=[pay(E,h,t,m) for t in (0,1,2)];YY=np.stack([r[0] for r in other]+list(Y));HH=np.stack([r[1] for r in other]+list(H));aux=[r[2] for r in other];L.put(x,HH,YY-YY[:,:1],G,ordinary['root'],c,act['verified'].delta(),act['verified'].mean,held);ic=canon(raw_old);pre=sta(ep.pre)
  for n in ('verified','random_practice'):
   p=nom[n];L.verified_example(n,pre,ic,[(oi,held[0]),(oi if p==0 else p,held[p])])
  term=dict(extra=act['verified'].delta(),scalar=act['verified'].mean)
 return dict(h=h,rt=ordinary['root'],goal=g,menu=codes(m),orig=z['sid'],nearest=[] if loc.empty else loc.roots,sent=sent,anticipated=anticipated,randoms=randoms,beta=beta,Q=Q,nom=nom,keep=keep,confirm=confirm,dy2=dy2,margin=signed,held=Y,heldids=[v[2] for v in paid],tuition=aux,saved=term,elected=role_final)
class Study:
 def __init__(self,i,c,r):
  self.i=i;self.cfg=c;self.W,self.lib,self.ip,self.old,self.late=sameC((c,r),i,None);self.d=self.W.d;self.A={};self.L={};self.doses={};self.pick={}
  for k in 'UT':
   d=A/'feedback_v402'/str(i)/k;self.A[k]=Agent.load(d)
   with np.load(d/'receipt.npz') as f:ww=f['w0']
   self.L[k]=Book(c['seed']+i*1001+(k=='T')*411,c,ww)
  self.mark('initial',0)
 def mark(self,n,w):
  z={k:s.snap() for k,s in self.L.items()};self.doses[n]={k:s['default'] for k,s in z.items()}
  with (self.d/(n+'.pkl')).open('xb') as f:pickle.dump(z,f,protocol=5)
  put(self.d/(n+'.json'),{k:{p:v for p,v in yy.items() if p in ('steps','roots','fit','adopted','reviewed','ordinary','beta')} for k,yy in z.items()})
 def freeze(self):
  self.pick={k:max(('verified','same_scalar','other_history','solo_scalar','random_practice','random_facts','process_only','keep_original'),key=lambda n:s.elect.get(n,0)) for k,s in self.L.items()};put(self.d/'trial_election.json',dict(pick=self.pick,sums={k:s.elect for k,s in self.L.items()}))
 def panel(self,ph,w):
  c=self.cfg;train=ph=='practice';Z,_,d,u,v=self.W.panel(ph,w,c['pool']);up=Counter(u);up.update(v);count=Counter()
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as wr:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,self.lib[k],self.ip[k]);E=Board(self.W,c,k,z,b,ph,w,self.old[k],self.late[k],wr);L=self.L[k];ag=self.A[k];rng=np.random.default_rng(c['seed']+self.i*53711+w*79217+int(k=='T')+{'practice':0,'trial':73001,'blind':189077}[ph]);ix=rng.permutation(np.flatnonzero(z['reach']));N=c['tasks'] if train else c['eval_tasks'];assert len(ix)>=N+(c['review'] if train else 0);samples=[];cases=[];reviews=[];ad=None
    if train:
     if w%c['block']==0:
      # Compare the actually tested local repair policy as a full default vs the one in use; random/ordinary are strong separately measured alternatives.
      L.block=dict(cand=L.propose('verified'),name=f'wave_{w}',old=L.default,d=0,n=0)
     E.stage='default_competition'
     for hh in ix[N:N+c['review']]:
      h=int(hh);ep,p,mm,oldslot=origin(E,h,ag,L.block['old'][0]);slot=choose(L.block['cand'],p,mm);E.log('compare_start',h,L.block['old'][1],L.block['name'],oldslot,slot,codes(mm));ys,rf=E.slate(h,-1,mm,[oldslot,slot]);delta=ys[slot][0]-ys[oldslot][0];L.block['d']+=delta;L.block['n']+=1;reviews.append([h,L.block['old'][1],L.block['name'],rf,ys[oldslot][1],ys[slot][1],delta])
    oldW=L.default[0];baselines={n:L.propose(n) for n in ('random_practice','ordinary','verified')} if not train else {}
    for hh in ix[:N]:
     h=int(hh);ep,p,mm,slot=origin(E,h,ag,oldW);a=E.start(h);E.stage='ordinary';E.log('act',h,L.default[1],slot,codes(mm),pid(ep.original));raw=E.play(h,-1,ep.original);ins=ep.after(raw);E.log('observed',h,raw['sid'],raw['bit'],a['g'],ins is not None);nr=dict(h=h,root=a['rt'],g=a['g'],bit=raw['bit'],sid=raw['sid'],slot=slot,policy=L.default[1],diagnosed=ins is not None)
     if ins is not None:cases.append(test(E,L,ins,ep,nr,raw,mm,slot,rng,train,self.pick.get(k)))
     E.stage='ordinary_learning' if train else 'external_defaults';ref=E.ref(h,-1);val=totalu(ref['bit'],raw['bit'],a['g']);nr.update(ref=ref['sid'],val=val,comp={})
     if train:L.ordinary(p,canon(mm),slot,val)
     else:
      o={**baselines,'frozen_V402':None,'retained':oldW};slots={n:choose(head,p,mm) for n,head in o.items()};slots['public_early_off']=1
      if ph=='blind':slots.update({'dose_'+n:choose(st[k][0],p,mm) for n,st in self.doses.items()})
      for n,jj in slots.items():
       qv=E.play(h,-1,mm[jj]);nr['comp'][n]=[jj,qv['sid'],totalu(ref['bit'],qv['bit'],a['g']),qv['bit']]
     samples.append(nr)
    if train:
     L.train(c['updates'])
     if (w+1)%c['block']==0:
      bb=L.block;won=bb['d']>0;L.rev+=1;L.ad+=int(won)
      if won:L.default=[bb['cand'],bb['name']]
      ad=[bb['old'][1],bb['name'],bb['d'],bb['n'],won,L.default[1]]
    put(d/(k+'_cases.json'),dict(samples=samples,failures=cases,reviews=reviews,adoption=ad,cost=E.ct));count.update(E.ct)
  put(d/'usage.json',dict(native=count,upstream=up));return count

