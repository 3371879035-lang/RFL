from questions396 import *
import copy
def bagadd(one,more):return {k:np.concatenate([v,more[k]]) for k,v in one.items()}
def choosepack(obj,parts,nom):return obj.action(parts,nom)
def serial(z):
 return {str(k):dict(d=int(t['d']),name=FN396[t['d']],cut=float(t['cut']),pool=t['pool'].tolist(),sides=t['sides'].tolist()) for k,t in z.rules.items()}
def dumpmodel(obj):
 return dict(mu=obj.mu,sd=obj.sd,rules=obj.rules,n=obj.net.state_dict(),w=obj.w.copy(),sham=obj.sham.copy(),gen=obj.generation)
class Study:
 def __init__(self,i,C,r):
  self.i=i;self.C=C;self.W=World(i,C,r);self.out=self.W.d;self.L=js(LAST/'app1'/str(i)/'library.json');self.pp={k:init394(i,k)['augmented'] for k in K};self.nm={k:getprior(i,k) for k in K};self.D={};self.ret={};self.hist={};self.objs={};self.book={};self.nfit=0
  for k in K:
   bg=arr(HERE/'background2'/(str(i)+k+'.npz'))
   for role in RLS:self.D[k,role]=bg;self.ret[k,role]='frozen'
  self.snap('initial');self.fit(0)
 def snap(self,n):self.hist[n]=self.ret.copy();put(self.out/(n+'.json'),{k+'/'+a:v for (k,a),v in self.ret.items()})
 def fit(self,gen):
  meta={};params={}
  for k in K:
   common=None
   for role in RLS:
    ky=k,role;v=common if gen==0 and common is not None else Condition(self.D[ky],self.C,self.C['seed']+self.i*137+int(k=='T')*13,gen)
    if gen==0:common=v;v=clone(v)
    self.objs[ky]=v;meta[k+'/'+role]=dict(v.diag,conditions=serial(v));params[k+'/'+role]=dumpmodel(v)
  self.nfit=gen;put(self.out/f'condition_{gen:04}.json',meta);torch.save(params,self.out/f'condition_{gen:04}.pt')
 def panel(self,ph,j):
  C=self.C;practice=ph=='practice';stage='discover' if practice and j%C['cycle']<C['cycle']-1 else 'audition' if practice else ph
  if stage=='discover' and j and j%C['cycle']==0:self.fit(j)
  Z,rs,d,up,sc=self.W.panel(ph,j,(C['pool'] if stage=='discover' else C['audition_pool']) if practice else None)
  buf={};states={};sessions={};Cmd={};Objs={};M={};cost=Counter({'up/'+k:int(v) for k,v in up.items()});cost.update(sc);opts={};ccall={}
  for k,z in Z.items():
   v=View(z,self.L[k],self.pp[k]);pr=[max(opt,key=h.get) for opt,h in zip(v.options,v.val)];u=[];rl=[]
   for h,a in enumerate(pr):
    op,r=apply(v.program[a],z['x'][h],int(z['base'][h]),z['legal'][h]);u.append(op);rl.append(r)
   u=np.array(u,int);X=np.stack([data4(x,a) for x,a in zip(z['x'],u)]);ss=[Session(self.W,z,h,u[h]) for h in range(len(u))];sessions[k]=ss
   nom=np.array([s.o5[9] if s.o5 else -3 for s in ss]);live=nom>=0;o=np.zeros((len(ss),15),np.float32);original=nom.copy();obs=[]
   for h,s in enumerate(ss):
    if live[h]:o[h]=observed(s.o4,s.o5,s.did[4]);original[h]=later(rl[h],zx(z['x'][h],s.o4,s.o5,int(u[h]),s.did[4]),int(nom[h]))
    obs.append(dict(root=int(z['ids'][h]),o5=s.o5,exec4=int(s.did[4]) if s.o4 is not None else None))
   p,nu,opencode,ci=base(self.nm[k],X,o,z['g']);correct=nu.sum(-1);frozen=np.where(~live,-3,np.where(correct.max(1)>0,correct.argmax(1),nom));states[k]=dict(x=X,o=o,p=p,nu=nu,g=z['g'],u=u,nom=nom,root=z['ids']);oldgap=np.abs(correct-opencode);M[k]=oldgap;cmd=dict(natural=nom,original=original,frozen=frozen);labs={};qq={};fore={};met={}
   for role in RLS:
    s=self.objs[k,role];q=s.parts(X,o,p,nu,nom);q['w']=s.w.copy();qq[role]=q;fore[role+'_prob']=q['p'].astype(np.float32);fore[role+'_gain']=q['v'].astype(np.float32);fore[role+'_side']=q['side'];fore[role+'_w']=s.w.copy();fore[role+'_wrong']=s.sham.copy();cmd[role+'/candidate']=s.action(q,nom);cmd[role+'/no_receipt_update']=s.action(q,nom,'before_receipts');cmd[role+'/misbound']=s.action(q,nom,'misbound');met[role]=s.generation
    en={'retained':self.ret[k,role]}
    if ph=='blind':en.update({label:S[k,role] for label,S in self.hist.items()});en['selected']=self.choice[k,role]
    for label,id0 in en.items():
     if isinstance(id0,str) and id0 in ('natural','original','frozen'):a=cmd[id0]
     else:
      z0=self.book[id0];a=z0.action(z0.parts(X,o,p,nu,nom),nom)
     cmd[role+'/'+label]=a;labs[role+'/'+label]=id0
   Cmd[k]=cmd;Objs[k]=qq;opts[k]=dict(references=labs,gen=met,prefix=obs);buf[k]=dict(archive_count=len(X));np.savez_compressed(d/(k+'_issued.npz'),**{**fore,**cmd,'nom':nom,'u':u,'p0':p,'nu':nu,'x':X,'o':o,'g':z['g'],'roots':z['ids'],'oldgap':oldgap})
  put(d/'before_outcomes.json',dict(stage=stage,options=opts))
  with gzip.open(d/'acting.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log,gzip.open(d/'reference.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rl:
   nn=Native(self.W,rl);cache={};reference={};halt={};trials={};dec={};cum=0
   def act(k,h,a):
    nonlocal cum
    h,a=int(h),int(a);ky=k,h,a
    if ky not in cache:
     ss=sessions[k][h];ss=ss if ss is not None else Session(self.W,Z[k],h,int(states[k]['u'][h]));s0=opts[k]['prefix'][h];assert s0['o5']==ss.o5 and (ss.o4 is None or ss.did[4]==s0['exec4']);sessions[k][h]=None;q,tr=ss.finish(len(cache)+1,k,a,log);cache[ky]=q,tr;cum+=q['steps']
    return cache[ky]
   for k,z in Z.items():
    cc=Cmd[k];service=[];fail={r:[] for r in RLS}
    for h in range(len(z['ids'])):
     b=nn.run(k,z,h,'reference','reference')[0];reference[k,h]=b;line={}
     for role in RLS:
      q,_=act(k,h,cc[role+'/retained'][h]);bad=not bool(q['bit']&int(z['g'][h]));fail[role].append(bad);line[role]=q;cost[k+'/'+role+'/service_steps']+=q['steps']
     service.append({'h':h,'ref':b,'experienced':line})
    halt[k]=(service,{a:np.array(w,bool) for a,w in fail.items()})
   put(d/'ordinary.json',{k:x[0] for k,x in halt.items()})
   if stage=='discover':
    proposals={};witness={}
    for k,z in Z.items():
     s=states[k];pr=self.nm[k];ctx=np.c_[(s['x']-pr.mu)/pr.sd,(s['o']-pr.ou)/pr.os];lot=C['lottery']+17711*self.i+j*211+int(k=='T')*19
     proposals[k],wt=select(s['g'],s['nom'],s['root'],Objs[k],halt[k][1],ctx,M[k],lot,C['pairs']);witness[k]=list(map(int,wt))
    put(d/'paired_questions_before_tests.json',dict(tickets=proposals,witness=witness))
    for k,z in Z.items():
     for role in RLS:
      s=states[k];v=self.objs[k,role];rows=[];paired=[];ps=[];ns=[]
      for t in proposals[k][role]:
       ii,jj=t['h'];a=t['a'];facts=[];refpaths=[]
       for h in (ii,jj):
        b=reference[k,h];nom=int(s['nom'][h]);bb,tb=act(k,h,nom);ba,ta=act(k,h,a);row=make(z,h,int(s['u'][h]),a,b['bit'],(bb['bit'],tb),(ba['bit'],ta));rows.append(row);ps.append(s['p'][h,a]);ns.append(s['nu'][h,a]);facts.append(int(DEL[row[6]]));refpaths.append([b['id'],bb['id'],ba['id'],row[6]]);cost[k+'/'+role+'/trial_steps']+=b['steps']+bb['steps']+ba['steps']
       w0,w1=v.measured(Objs[k][role],*facts,a,ii,jj);paired.append(dict(h=[ii,jj],a=a,observed=facts,paths=refpaths,before=w0.tolist(),after=w1.tolist()))
      if rows:
       nv=packt(rows);nv['p']=np.array(ps);nv['nu']=np.array(ns);self.D[k,role]=bagadd(self.D[k,role],nv)
      trials[k+'/'+role]=paired;cost[k+'/'+role+'/tickets']+=len(paired)
    put(d/'factual_answers.json',trials)
   else:
    for k,z in Z.items():
     cand=Cmd[k];scores=Counter();allrows=[]
     for h,b in enumerate(halt[k][0]):
      rr=reference[k,h];acts=sorted(set(v[h] for v in cand.values())) if stage=='audition' else (list(range(4)) if states[k]['nom'][h]>=0 else [-3]);actual={int(a):act(k,h,a)[0] for a in acts};scored={int(a):uof(rr['bit'],q['bit'],z['g'][h]) for a,q in actual.items()};vals={n:scored[v[h]] for n,v in cand.items()};scores.update(vals);allrows.append(dict(root=int(z['ids'][h]),actual=actual,values=vals))
     ch={}
     for role in (() if stage=='blind' else RLS):
      old=self.ret[k,role];opts0=[role+'/retained','natural','original','frozen',role+'/candidate'];best=max(opts0,key=scores.get)
      if best==role+'/candidate':
       id0=f'{k}_{role}_{ph}_{j:03}';self.book[id0]=clone(self.objs[k,role])
      elif best==role+'/retained':id0=old
      else:id0=best
      if stage=='audition':self.ret[k,role]=id0
      if stage=='trial':self.choice[k,role]=id0
      ch[role]=dict(old=old,option=best,id=id0)
     dec[k]=dict(scores=dict(scores),retention=ch);trials[k]=allrows
    put(d/'completed_programs.json',trials);put(d/'after_whole_trial.json',dec)
   cost.update(episodes=len(cache)+nn.n,steps=cum+nn.steps,reference=nn.n,acting=len(cache))
  put(d/'cost.json',dict(stage=stage,n=cost));return stage,dict(cost)

