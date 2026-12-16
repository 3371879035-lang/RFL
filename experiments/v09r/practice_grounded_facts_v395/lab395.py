from ports395 import *
from belief395 import Belief,METHODS,events
import gzip,itertools
ROLES=('scalar','terminal','scrambled','aligned','ordinary')
def approach(role):return ('O','aligned') if role=='ordinary' else ('D',role)
def sid(k,arm,j):return k+arm+str(j)
def datafile(d,n):return d/(n+'.npz')
class Research:
 def __init__(self,i,C,r):
  self.i=i;self.c=C;self.w=World(i,C,r);self.d=self.w.d;self.lib=js(LAST/'app1'/str(i)/'library.json');self.pm={k:init394(i,k)['augmented'] for k in K};self.data={};self.bel={};self.ret={(k,n):None for k in K for n in ROLES};self.history={};self.latest=0;self.choice={};self.tapes={}
  for k in K:
   arch=arr(ROOT/'inherited_training'/(str(i)+k+'.npz'))
   for arm in ('D','O'):self.data[k,arm]=arch
  self.snap('initial');self.fit(0)
 def snap(self,n):
  self.history[n]=self.ret.copy();put(self.d/(n+'.json'),{k+'/'+nm:v for (k,nm),v in self.ret.items()})
 def fit(self,j):
  C=self.c;t={};store={}
  for k in K:
   for arm in ('D','O'):
    nm=sid(k,arm,j)
    # Exact initial archive model in both inquiry arms, then each is fit to its own real practice.
    if j==0 and arm=='O':self.bel[nm]=self.bel[sid(k,'D',0)];t[nm]={'same_initial_as':sid(k,'D',0)};continue
    obj=Belief(self.data[k,arm],C,C['seed']+433*self.i+int(k=='T')*17,arm=='D',j);self.bel[nm]=obj;t[nm]=obj.detail;store[nm]=dict(qs=obj.qs,mu=obj.mu,sd=obj.sd,local=obj.local,mix=obj.mix,net={n:[m.state_dict() for m in v] if isinstance(v,list) else v.state_dict() for n,v in obj.nets.items()})
  self.latest=j;put(self.d/f'fit_{j:03}.json',t);torch.save(store,self.d/f'fit_{j:03}.pt')
  keep={x for S in [self.ret]+list(self.history.values()) for x in S.values() if x is not None}|{sid(k,a,j) for k in K for a in ('D','O')}
  for n in list(self.bel):
   if n not in keep:del self.bel[n]
 def state(self):return {'latest':self.latest,'ret':{k+'/'+n:z for (k,n),z in self.ret.items()}}
 def block(self,ph,j):
  C=self.c;pr=ph=='practice';stage='audition' if pr and j%C['cycle']==C['cycle']-1 else 'discover' if pr else ph
  if stage=='audition':self.fit(j+1)
  Q,rs,d,up,sc=self.w.panel(ph,j,(C['pool'] if stage=='discover' else C['scope_pool']) if pr else None);P={};V={};Yhat={};PQ={};meta={};all0={};orders={};cost=Counter({'up/'+n:int(v) for n,v in up.items()});cost.update(sc)
  for k,z in Q.items():
   v=View(z,self.lib[k],self.pm[k]);V[k]=v;preds={};names={};PC={};table={};families={};armq={}
   def cmd(role,id0):
    if id0 is None:return prior
    a,n=approach(role)
    if id0 not in preds:
     preds[id0]=self.bel[id0].predict(v.x,v.v,v.g,v.r,True)
    return v.command(preds[id0][n]['ds'])[0]
   prior=np.array([max(o,key=vp.get) for o,vp in zip(v.options,v.val)],int);PC['prior']=prior.tolist();PC['hold']=[-1]*v.n
   for name in (ROLES if stage!='discover' else ('aligned','ordinary')):
    arm,n=approach(name);ci=sid(k,arm,self.latest);key=k+'/'+name;rt=self.ret[k,name];types=[('ret',rt),('shadow',ci)]
    if ph=='blind':types.extend((ss,A[k,name]) for ss,A in self.history.items())
    for typ,ref in types:PC[name+'/'+typ]=cmd(name,ref).tolist();names[name+'/'+typ]=ref
    p=preds[ci][n];table[name+'_ds']=p['ds']
    if 'pt' in p and stage!='discover':table[name+'_pt']=p['pt'].astype(np.float32)
    if n in ('aligned','scrambled'):
     if stage!='discover' or name in ('aligned','ordinary'):
      ac=preds[ci][n];armq[name]=ac;families[name]=ac['qs'];table[name+'_ef']=ac['ef'].astype(np.float32);table[name+'_views']=ac['views'].astype(np.float32);table[name+'_question']=ac['question'].astype(np.float32);table[name+'_ev']=ac['ev'].astype(np.float32)
    if ph=='blind':PC[name+'/selected']=PC[self.choice[key]]
   rng=np.random.default_rng(C['lottery']+self.i*4027+(k=='T')*1163+j*131);eligible=[h for h,pp in enumerate(v.of) if pp];root_order=list(map(int,rng.permutation(eligible)));rd={h:[int(rng.choice(v.of[h])),float(rng.random())] for h in root_order};P[k]=PC;Yhat[k]=preds;PQ[k]=armq;meta[k]=dict(choices=PC,refs=names,paired_index=v.meta,questions=families,schedule=root_order,draw=rd);orders[k]=(root_order,rd)
   npz(d/(k+'_forecasts_before.npz'),**table)
  put(d/'submitted_before_service.json',dict(stage=stage,state=self.state(),history=meta))
  with gzip.open(d/'physical.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   ll=Log(f);native=Native(self.w,ll);past={};calls={}
   def run(k,h,a):
    ky=k,int(h),int(a)
    if ky not in calls:
     ref=a==-2;v=V[k];q=native.run(k,Q[k],int(h),'reference' if ref else 'policy','reference' if ref else 'program/'+str(a),rules=None if ref else v.program[a])[0];calls[ky]=q
    return calls[ky]
   for k,v in V.items():
    base=[];PC=P[k];n=v.n
    for h in range(n):
     if stage=='discover':rq={'prior':PC['prior'][h],'D':PC['aligned/ret'][h],'O':PC['ordinary/ret'][h]}
     else:rq={} # outcome-blind plans already submitted; full-root audition tests before adoption
     if rq:
      b=run(k,h,-2);line={'ref':b}
      for role,op in rq.items():
       q=run(k,h,op);line[role]={'op':op,'path':q,'failed':not bool(q['bit']&int(v.z['g'][h]))};cost[k+'/'+role+'/service_steps']+=q['steps']
      base.append(line)
    past[k]=base
   if stage=='discover':
    put(d/'ordinary_first.json',past);tickets={};labels={}
    for k,v in V.items():
     order,rd=orders[k];budget=min(len(order),C['paid'])
     for ar,role in [('D','aligned'),('O','ordinary')]:
      name=k+'/'+ar;p=PQ[k][role];qn=self.bel[sid(k,ar,self.latest)].qs;PC=P[k];prop=[]
      for h in order:
       pp=v.of[h];old=PC[role+'/ret'][h];pot=[j0 for j0 in pp if old in v.pairs[j0]]
       if not pot:continue
       j0=max(pot,key=lambda jj:p['question'][jj].max());w=int(p['j'][j0]);priority=float(p['question'][j0,w]);prop.append((priority,rd[h][1],h,j0))
      ownfail=sorted([v0 for v0 in prop if past[k][v0[2]][ar]['failed']],reverse=True);scheduled=order[:budget] if ar=='O' else order[:(budget+3)//4];sel=[(h,rd[h][0],False) for h in scheduled];seen=set(scheduled)
      if ar=='D':
       for _,_,h,ii in ownfail:
        if len(sel)>=budget:break
        if h not in seen:sel.append((h,ii,True));seen.add(h)
       for h in order:
        if len(sel)>=budget:break
        if h not in seen:sel.append((h,rd[h][0],False));seen.add(h)
      tx=[]
      for h,ii,trigger in sel:
       j0=int(p['j'][ii]);jcol,cut=qn[j0];a,b=v.pairs[ii];tx.append(dict(h=h,root=int(v.z['ids'][h]),at=ii,a=a,b=b,trigger=trigger,failure_path=past[k][h][ar]['path']['id'] if trigger else None,event_index=j0,feature=FN[jcol],cut=cut,pred=p['ef'][ii,j0].tolist(),rival=p['views'][ii,:,j0].tolist(),if_real=p['ev'][ii,j0].tolist(),priority=float(p['question'][ii,j0]),rank=float(p['ds'][ii])))
      tickets[name]=tx
    put(d/'test_committed_before_intervention.json',tickets)
    for k,v in V.items():
     for ar in ('D','O'):
      name=k+'/'+ar;qt=self.bel[sid(k,ar,self.latest)].qs;recs=[];new=[]
      for t in tickets[name]:
       h=t['h'];a,b=t['a'],t['b'];ref=run(k,h,-2);aa=run(k,h,a);bb=run(k,h,b);fa=ll.fact[aa['id']];fb=ll.fact[bb['id']];r=srow(v,h,a,b,ref['bit'],aa['bit'],bb['bit'],fa,fb);new.append(r);j0=t['event_index'];ev=int(events(r[6][None,:],qt)[0,j0]);T=r[5];g=r[2];y=uof(ref['bit'],aa['bit'],g)-uof(ref['bit'],bb['bit'],g);recs.append(dict(root=t['root'],h=h,a=a,b=b,ref=ref['id'],paths=[aa['id'],bb['id']],T=T,answered=ev,d=y));cost[name+'/pairs']+=1;cost[name+'/query_steps']+=ref['steps']+aa['steps']+bb['steps']
      if new:
       observed=pack(new);npz(d/(k+ar+'_observed.npz'),**observed);self.data[k,ar]=combined(self.data[k,ar],observed)
      labels[name]=recs
    put(d/'personal_evidence.json',labels)
   else:
    results={};decision={};newids={}
    for k,v in V.items():
     PC=P[k];n=v.n;ys={t:[] for t in PC};rows=[]
     for h in range(n):
      ref=run(k,h,-2);need=v.options[h] if ph in ('trial','blind') else sorted(set(q[h] for q in PC.values()));facts={};val={}
      for a in need:
       q=run(k,h,a);val[a]=uof(ref['bit'],q['bit'],v.z['g'][h]);facts[a]=q
      for t,l in PC.items():ys[t].append(val[l[h]])
      rows.append(dict(root=int(v.z['ids'][h]),h=h,ref=ref,actual=facts))
     score={t:sum(q) for t,q in ys.items()};results[k]=rows;decision[k]={'score':score}
     if stage=='audition':
      rr={}
      for role in ROLES:
       a,nm=approach(role);rr[role]=score[role+'/shadow']>score[role+'/ret'];old=self.ret[k,role];self.ret[k,role]=sid(k,a,self.latest) if rr[role] else old
      decision[k]['install']=rr
     if ph=='trial':
      for role in ROLES:
       chosen=max(['prior',role+'/ret',role+'/shadow'],key=score.get);self.choice[k+'/'+role]=chosen
    put(d/'experienced_whole_programs.json',results);put(d/'comparison_after_experience.json',decision)
   cost['episodes']=native.n;cost['steps']=native.steps
  put(d/'physical_cost.json',dict(stage=stage,counts=cost));return stage,dict(cost)

