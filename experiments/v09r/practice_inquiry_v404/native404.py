from pathlib import Path
import sys,time,copy,gzip,pickle,json,hashlib
from collections import Counter
P=Path(__file__).resolve().parent;PRE=P.parent/'testable_process_v403';sys.path.insert(0,str(PRE))
from native_component403 import sameC,V,Board,Agent,origin,Reader,feature,signatures,M,events,SENSORS,find_steps,fx,all4,codes,put,j,np
from adaptive404 import MODES,joint,receipt,target_future
from inquire404 import CrossExam
def pk(p):
 with p.open('rb') as f:return pickle.load(f)
def save(p,z):
 with p.open('xb') as f:pickle.dump(z,f,protocol=5)
def labels(z):
 return [[int(q['u']),int(q['a']),int(q['b'])] for q in z]
class Study:
 def __init__(self,i,cfg,out):
  self.i=i;self.c=cfg;self.W,self.lib,self.ip,self.early,self.late=sameC((cfg,out),i,None);self.d=self.W.d;self.up=pk(PRE/'run1'/str(i)/'min10.pkl');self.ag={k:Agent.load(PRE/'feedback_v403'/str(i)/k) for k in 'UT'}
  self.fit={};self.inc={};self.cand={};self.sum={};self.hist={k:[] for k in 'UT'}
  for k in 'UT':
   self.fit[k],self.inc[k]=pk(P/'warm1'/f'{i}.pkl');self.cand[k]=self.inc[k];self.sum[k]=np.zeros(3)
  self.mark('initial',0)
 def mark(self,n,w):
  save(self.d/(n+'.pkl'),self.inc);put(self.d/(n+'.json'),{k:dict(waves=w,deployed=self.inc[k].tag,reader_roots=self.fit[k].ra[1].roots,value_roots=self.fit[k].qroot,steps=self.fit[k].grad,admitted=sum(e['admitted'] for e in self.hist[k])) for k in 'UT'})
 def begin(self,w):
  for k in 'UT':
   self.cand[k]=self.fit[k].fit('wave_'+str(w),12) if w else self.inc[k];self.sum[k]=np.zeros(3)
 def panel(self,ph,w):
  c=self.c;train=ph=='practice';block=c['block']
  if train and w%block==0:self.begin(w)
  Z,_,d,u,v=self.W.panel(ph,w,c['pool']);up=Counter(u);up.update(v);cost=Counter()
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fh:
   for track in 'UT':
    z=Z[track];b,_=V.public_rule(z,self.lib[track],self.ip[track]);E=Board(self.W,c,track,z,b,ph,w,self.early[track],self.late[track],fh)
    rng=np.random.default_rng(c['seed']+w*95147+self.i*37171+(track=='T')+int(not train)*981971);hhs=rng.permutation(np.flatnonzero(z['reach']))[:c['tasks'] if train else c['eval_tasks']];records=[]
    for h0 in hhs:records.append(self.task(track,int(h0),E,rng,train))
    if train and (w+1)%block==0:
     dt,dl,n=self.sum[track];admit=bool(dt>0 or (dt==0 and dl>0));old=self.inc[track].tag;new=self.cand[track].tag
     if admit:self.inc[track]=self.cand[track]
     rec=dict(wave=w,old=old,new=new,term=float(dt),local=float(dl),eligible=int(n),admitted=admit,kept=self.inc[track].tag);self.hist[track].append(rec);E.log('admission',rec)
    put(d/(track+'_cases.json'),dict(samples=records,after=self.inc[track].tag,candidate=self.cand[track].tag));cost.update(E.ct)
  put(d/'usage.json',dict(native=cost,up=up));return cost
 def task(self,k,h,E,rng,train):
  sv=self.up[k];ag=self.ag[k];a=E.start(h);ep,_,_,slot=origin(E,h,ag,sv['default'][0]);m=ep.menu;g=a['g'];E.stage='ordinary';E.log('start',h,slot,codes(m));o=E.play(h,-1,m[0]);ins=ep.after(o);E.log('observed',h,o['sid'],o['bit'],g,ins is not None)
  ind=self.inc[k];cand=self.cand[k] if train else ind;res=dict(h=h,root=a['rt'],g=g,bit=o['bit'],sid=o['sid'],menu=codes(m),deployed=ind.tag,challenger=cand.tag)
  if ins is None:return res
  loc=sv['store'].lookup(feature(ep,o,ins),signatures(m));rd=Reader(loc,ins.B,sv['cal'],sv['beta']);draw0=(int(rng.choice(ins.B.ii)),int(rng.integers(M)));jj,cc,sg0,pre=rd.issue(uniform=draw0);t=5+cc//5;dim=int(SENSORS[cc%5]);E.stage='parent';E.log('parent_question',h,jj,cc,sg0,pre)
  ys,rf=E.slate(h,0,m,[0,jj]);L=E.play(h,0,m[0]);J=E.play(h,0,m[jj]);dy=ys[jj][0]-ys[0][0];seen=int(events(J,L)[cc]);rd.read(jj,cc,dy,seen);post=rd.forecast(jj,cc);sg=1 if post[1]>post[3] else 3;ts=find_steps(L,J,t);E.log('parent_receipt',h,rf,L['sid'],J['sid'],dy,seen,sg,ts);res.update(j=jj,c=cc,t=t,dim=dim,sg=sg,sg0=sg0,pre=pre,post=post,seen=seen,dy=dy,first=[rf,L['sid'],J['sid']],draw0=draw0,ts=ts)
  if not ts:return res
  rows=[]
  for u in ts:
   x,y=fx(L,J,t,dim,sg,u,ts,g,dy,pre,post);rows.append(dict(u=u,a=int(L['sub'][u]),b=int(J['sub'][u]),xf=y))
  X=np.array([q['xf'] for q in rows]);N=len(rows);res['actions']=labels(rows);res['X']=X
  def test(idx,tape,ids=(0,1,2,3)):
   row=rows[idx];return all4(E,h,tape,ep,jj,row['u'],row['a'],row['b'],t,dim,ids)
  draw=int(rng.integers(N));other=(int(rng.integers(1,N)) if N>1 else 0);actors={n:CrossExam(cand if n=='candidate' else ind,rows,sg,n) for n in MODES};pr=actors['active'].prior();E.stage='first_component';E.log('first_issue',h,0,ts[0],res['actions'],pr[:,0]);first=test(0,1)
  sec={};read1={};p1={};prior_second=int(np.argmax(ind.qscore(X,[],'active')));E.stage='second_issue'
  for n,v in actors.items():
   y=sec['active'] if n in ('yoked_scalar','no_final') else None;sec[n],pp=v.first(first,draw,other,y);read1[n]=pp[:,0].tolist();p1[n]=pp[:,1:].max(1).tolist()
  sc={n:ind.qscore(X,actors['active'].H,n).tolist() for n in ('active','static','solo_scalar')};E.log('second_question',h,first,sec,draw,other,read1,sc);E.stage='second_practice';secs={ii:test(ii,2) for ii in sorted(set(sec.values()))}
  local={};nom={};mu={};pred={};beliefs={}
  for n,v in actors.items():
   local[n],nom[n],mu[n],pp=v.second(secs[sec[n]]);pred[n]=pp[:,0].tolist();beliefs[n]=pp[local[n]].tolist()
  E.stage='final_nomination';E.log('nominate',h,local,nom,mu);E.stage='whole_confirmation';con={n:test(local[n],3,(0,nom[n])) for n in MODES};kept={};margin={}
  for n,v in actors.items():kept[n],margin[n]=v.whole(con[n])
  E.log('lock',h,con,kept,margin);E.stage='independent_future';held=[[test(ii,v) for v in range(4,8)] for ii in range(N)]
  H=np.array([[receipt(x,sg) for x in z] for z in held]);Y=target_future(H)
  du=lambda n:float(Y[local[n],kept[n]]) if kept[n] else 0.
  jl=lambda n:float(Y[local[n],0]);gain={n:du(n) for n in MODES};support={n:jl(n) for n in MODES}
  tuition=None
  if train:
   E.stage='post_lock_teaching';tuition=[[test(ii,t0) for t0 in (1,2)] for ii in range(N)];R=np.array([[receipt(v0,sg) for v0 in z] for z in tuition]);le=self.fit[k]
   # The deployed incoming reader generates all hypothetical next decisions BEFORE any fit on this root.
   le.add_value(X,R[:,0],R[:,1],Y,ind.R);le.add_reader(X,R[:,0],R[:,1],Y)
   for n,rich in [('active',True),('solo_scalar',False)]:
    cur=con[n]['Y'];le.calibrate(rich,mu[n],cur[1]-cur[0],float(Y[local[n],nom[n]]))
   self.sum[k]+=[gain['candidate']-gain['active'],support['candidate']-support['active'],1]
  return dict(**res,pr=pr[:,0],anticipated=prior_second,draw=draw,other=other,q=sec,first_test=first,read1=read1,qscore=sc,second=secs,loc=local,nom=nom,mu=mu,pred=pred,selected=beliefs,con=con,keep=kept,margin=margin,held=held,gain=gain,support=support,tuition=tuition)
