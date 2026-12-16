from practice400b import *
import time
MENU=['native','ordinary','early','one_late','first_only','open','live','shadow','firstdiv']
def factory(name,R,O):return (name,O if name=='ordinary' else R)
def storeprogram(prog):return (prog[0],flat(prog[1]))
def hydrate(prog):return (prog[0],restore(prog[1]))
def play_panel(E,ids,programs,old,alias,lab):
 # Each plan is fixed before its episode; only the currently available local prefix can alter its next request.
 result=[];sc=Counter()
 for h0 in ids:
  h=int(h0);rows={}
  for key,(nm,pol) in programs.items():rows[key]=E.play(h,nm,pol,lab+'/'+key,old=(old[h][nm] if nm in ('old398','old399') else None))
  if alias is not None:rows['selected']=rows[alias]
  ref=E.ref(h);y0=E.val(h,rows['native']['id']);gain={key:E.val(h,r['id'])-y0 for key,r in rows.items()};sc.update(gain)
  result.append(dict(h=h,root=int(E.z['ids'][h]),b=int(E.b[h]),ref=ref['id'],arms=rows,gain=gain))
 return result,sc
class Study:
 def __init__(self,i,C,r):
  torch.set_num_threads(1);self.i=i;self.C=C;self.W=V.World(i,C,r);self.home=self.W.d;self.lib=j(V.LAST/'app1'/str(i)/'library.json');self.ip={k:V.init394(i,k)['augmented'] for k in K};self.pred=None
  self.R={k:Learner(C['seed']+11*i+int(k=='T'),True) for k in K};self.O={k:Learner(C['seed']+11*i+int(k=='T'),False) for k in K};self.inc={k:('native',self.R[k].policy) for k in K};self.snap={};self.trial={k:Counter() for k in K};self.select={};self.mark('initial',0);self.blocks={}
 def mark(self,tag,w):
  rec={k:dict(R=flat(self.R[k].policy),O=flat(self.O[k].policy),retained=storeprogram(self.inc[k]),noise=self.R[k].error/self.R[k].eno,rsteps=self.R[k].rounds,osteps=self.O[k].rounds,practice_sizes=[len(self.R[k].er),len(self.R[k].lr),len(self.O[k].er),len(self.O[k].lr)]) for k in K};torch.save(rec,self.home/(tag+'.pt'));self.snap[tag]={k:self.R[k].policy for k in K};put(self.home/(tag+'.json'),dict(wave=w,counts={k:{n:v for n,v in rec[k].items() if n in ('rsteps','osteps','practice_sizes')} for k in K}))
 def freeze(self):
  self.select={k:max(['retained']+MENU+['old398','old399'],key=lambda m:self.trial[k][m]) for k in K};put(self.home/'selection_before_blind.json',dict(scores=self.trial,selected=self.select));torch.save({k:dict(feedback=self.R[k].save(),ordinary=self.O[k].save(),retained=storeprogram(self.inc[k]),selected=self.select[k]) for k in K},self.home/'continuation.pt')
 def panel(self,ph,w):
  C=self.C;practice_stage=ph=='practice';want=C['pool'] if practice_stage else C['eval_pool'];Z,_,d,up,co=self.W.panel(ph,w,want);cost=Counter({'up/'+k:int(v) for k,v in up.items()});cost.update(co);W=self.W;mes={};ntr=0
  if not practice_stage and self.pred is None:self.pred=Predecessor(self.i)
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fl,gzip.open(d/'references.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rf,gzip.open(d/'old_prefix.jsonl.gz','xt',encoding='utf8',compresslevel=1) as of:
   for k in K:
    z=Z[k];b,rule=V.public_rule(z,self.lib[k],self.ip[k]);E=Env(W,k,z,b,fl,rf);L,O=self.R[k],self.O[k];rng=np.random.default_rng(C['seed']+self.i*719+57*(k=='T')+w*997+{'practice':0,'trial':51827,'blind':43853}[ph]);eligible=np.flatnonzero(z['reach']);order=rng.permutation(eligible);assert len(order)>C['review_cases']+C['scouts']+2
    sz=C['review_cases'] if practice_stage else min(C['eval_cases'],len(order));ids=list(map(int,order[:sz]));others=order[sz:];put(d/(k+'_division.json'),dict(available=len(z['g']),roots=z['ids'],legal=z['legal'],b=b,g=z['g'],eligible=eligible,review=ids,learning=others if practice_stage else [],seed=C['seed']));training=None;surfaces=[];selectrec=None
    if practice_stage:
     if w%C['block']==0:
      self.blocks[k]=dict(generation=w,R=L.policy,O=O.policy,utility=Counter(),inc=self.inc[k]);torch.save(dict(R=flat(L.policy),O=flat(O.policy),inc=storeprogram(self.inc[k])),d/(k+'_frozen_block.pt'))
     bk=self.blocks[k];roles={m:factory(m,bk['R'],bk['O']) for m in MENU};roles['retained']=bk['inc'];old=None;alias=None
    else:
     roles={m:factory(m,L.policy,O.policy) for m in MENU};roles.update({m:(m,L.policy) for m in ['mask','old398','old399']});roles['retained']=self.inc[k]
     E.phase('old_prep');old,ns=self.pred.decisions(W,k,z,b,rule,ids,of,rf);cost['old_prefix_steps']+=ns;alias=self.select[k] if ph=='blind' else None
     if ph=='blind':
      for tag,st0 in self.snap.items():roles[tag+'_shadow']=('shadow',st0[k])
    E.phase('whole_programs');actual,gains=play_panel(E,ids,roles,old,alias,ph);put(d/(k+'_executed_whole.json'),dict(actual=actual,gains=gains))
    if practice_stage:
     bk['utility'].update(gains)
     if (w+1)%C['block']==0:
      best=max(MENU,key=lambda m:bk['utility'][m]);adopt=bk['utility'][best]>bk['utility']['retained'];self.inc[k]=roles[best] if adopt else bk['inc'];selectrec=dict(birth=bk['generation'],winner=best,adopted=adopt,score=bk['utility'],retained_mode=self.inc[k][0])
     training=practice(E,L,O,rng,others,min(C['scouts'],len(others)-2),w);ntr+=training['credits']
     if (w+1)%C['period']==0:
      aa=L.fit(C['updates'],C['batch']);bb0=O.fit(C['updates'],C['batch']);put(d/(k+'_sleep.json'),dict(paired=aa,ordinary=bb0))
     cost[k+'/paired_credits']+=training['credits'];cost[k+'/ordinary_credits']+=training['ordinary']['credits'];cost[k+'/paired_practice_steps']+=training['steps'];cost[k+'/ordinary_practice_steps']+=training['ordinary']['steps']
    elif ph=='trial':self.trial[k].update(gains)
    elif ph=='blind':
     E.phase('sealed_opportunity_after_execution')
     for h in ids:
      bc=int(b[h]);coin=rng.random(5);rv=early_rival(E,h,L.policy,coin);arms=list(dict.fromkeys([bc,rv,*map(int,np.flatnonzero(z['legal'][h]))]))
      surfaces.append(dense(E,h,arms,L,False,coin))
    put(d/(k+'_evidence.json'),dict(training=training,admission=selectrec,surfaces=surfaces));cost.update(E.count);cost['reference']+=E.nr.n;cost['reference_steps']+=E.nr.steps;mes[k]=dict(n=len(ids),gains=gains)
  put(d/'cost.json',dict(counts=cost));return dict(cost=cost,ntr=ntr,mes=mes)

