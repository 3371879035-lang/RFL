from receipt_data395 import *
from signed_head395 import Response,NAMES
from world394 import pub
import argparse,time
from concurrent.futures import ProcessPoolExecutor
def signed(b,z,g):return uof(b,z,g)
class Session:
 def __init__(self,W,z,h,u):
  ky=tuple(map(int,z['ky'][h]));self.e=B.p.Port(*W.st.s.native_args(ky[0]),when=-1,move=None);self.root=ky[0];self.sub=[];self.did=[];self.o4=None;self.o5=None;self.h=h
  for t,a in enumerate(ky[1:]):
   o=self.ob();assert o==z['O'][h,t].tolist();self.send(t,a,o)
  o=self.ob();assert o==z['O'][h,3].tolist();self.send(3,int(z['ab'][h,z['p0'][h]]),o)
  if self.e.live:
   self.o4=self.ob();assert z['reach'][h] and self.o4==z['o4'][h].tolist();self.send(4,u,self.o4)
   if self.e.live:self.o5=self.ob()
  else:assert not z['reach'][h]
 def ob(self):o,a=self.e.public();return [*o,int(a)]
 def send(self,t,a,o):
  a=int(a if a>=0 else o[9]);self.e.when=t;self.e.move=a if a!=o[9] else None;self.e.step();assert self.e.receipt['submitted']==a;self.sub.append(a);self.did.append(self.e.receipt['executed'])
 def finish(self,sid,k,act,log):
  if self.o5 is not None:
   assert act in range(4);write(log,['send5',sid,k,self.h,self.root,self.sub[4],self.did[4],self.o5,act]);self.send(5,act,self.o5)
  else:assert act==-3
  e=self.e.finish();tr=pub(e);bit=int(e.result);assert self.did==[q[2] for q in tr[:len(self.did)]];write(log,['finish',sid,k,self.h,self.root,act,bit,tr,self.sub,self.did]);return dict(id=sid,bit=bit,steps=len(tr),late=act),tr
def job(arg):
 i,C,r=arg;W=World(i,C,r);out=W.d;L=js(LAST/'app1'/str(i)/'library.json');prior={k:init394(i,k)['augmented'] for k in K};D={k:arr(ROOT/'timing_history'/(str(i)+k+'.npz')) for k in K};ret={k:('original',0) for k in K};Ms={};chosen={};total=Counter()
 def fit(gen):
  cr={};saved={}
  for k in K:
   m=Response(D[k],C,C['seed']+i*1119+43*(k=='T'),gen);Ms[k,gen]=m;cr[k]=m.detail;saved[k]=dict(net={nm:t.state_dict() for nm,t in m.mods.items()},pnet=m.pnet.state_dict(),centres=m.centres,shift=m.ou,scale=m.os,mu=m.mu,sd=m.sd,temp=m.temp,freq=m.dist)
  put(out/f'learned_{gen}.json',cr);torch.save(saved,out/f'learned_{gen}.pt')
 fit(0);gen=0
 for ph,j in [('practice',n) for n in range(C['stages'])]+[('trial',0)]+[('blind',n) for n in range(C['blind_panels'])]:
  stage='audition' if ph=='practice' and j==C['interim_panel'] else 'discover' if ph=='practice' else ph
  if stage=='audition' or ph=='trial':gen+=1;fit(gen)
  Z,rs,d,up,sc=W.panel(ph,j,None);packets={};X={};commands={};pre={};views={};plan={};receipt={};sessions={};forecasts={};old={};future={};paid={};evidence={};cost=Counter({'up/'+k:int(v) for k,v in up.items()});cost.update(sc)
  for k,z in Z.items():
   V=View(z,L[k],prior[k]);views[k]=V;pr=[max(opts,key=p.get) for opts,p in zip(V.options,V.val)];u=[];rules=[]
   for h,a in enumerate(pr):
    act,rl=apply(V.program[a],z['x'][h],int(z['base'][h]),z['legal'][h]);u.append(int(act));rules.append(rl)
   X[k]=np.stack([data4(x,a) for x,a in zip(z['x'],u)]);rng=np.random.default_rng(C['seed']+887*i+127*j+79*(k=='T')+{'practice':0,'trial':34037,'blind':77007}[ph]);uniforms=rng.random(len(u));order=rng.permutation(len(u)).tolist();randact=rng.integers(4,size=len(u)).tolist();old[k]=(pr,u,rules,order,randact);mc={m:[m,gen] for m in NAMES};mc['ret']=list(ret[k]);mc['selected']=[*chosen[k]] if ph=='blind' else ['original',0];plan[k]=mc;gg=set(t for n,t in mc.values() if n not in ('original','natural'))|{gen};zz={};buf=dict(u=np.array(u),prior_program=np.array(pr),uniforms=uniforms,order=np.array(order),random_late=np.array(randact))
   for g in gg:
    M=Ms[k,g];tt=M.tables(X[k],z['g']);v=M.precommit(tt,uniforms);zz[g]=(tt,v)
    for n,val in v.items():buf[str(g)+'_'+n]=val
    buf[str(g)+'_pi']=tt['pi'];buf[str(g)+'_process_value']=tt['u']['process']
   packets[k]=zz;npz(d/(k+'_plan_before_first_action.npz'),**buf)
  put(d/'complete_reaction_plans.json',dict(stage=stage,generation=gen,controllers=plan))
  # Obtain the actual response to the already frozen t4 choice, do *not* finish/restart these sessions for the actual first task.
  for k,z in Z.items():
   pr,u,rules,order,randact=old[k];ss=[Session(W,z,h,u[h]) for h in range(len(u))];sessions[k]=ss;live=np.array([s.o5 is not None for s in ss]);hf=np.flatnonzero(live);raw=np.zeros((len(ss),15),np.float32)
   for h in hf:raw[h]=observed(ss[h].o4,ss[h].o5,ss[h].did[4])
   obs_code={g:Ms[k,g].encode(raw) for g in packets[k]};nom=np.array([s.o5[9] if s.o5 else -3 for s in ss]);original=np.array([later(rules[h],zx(z['x'][h],s.o4,s.o5,u[h],s.did[4]),nom[h]) if s.o5 else -3 for h,s in enumerate(ss)]);cc={}
   for name,(m,g) in plan[k].items():
    if m=='original':val=original.copy()
    elif m=='natural':val=nom.copy()
    else:
     t=packets[k][g][1][m];val=t[np.arange(len(u)),obs_code[g]] if t.ndim==2 else t.copy();val=np.where(~live,-3,np.where(val<0,nom,val))
    cc[name]=val.tolist()
   commands[k]=cc;receipt[k]=dict(actual_code={str(g):np.where(live,co,-1).tolist() for g,co in obs_code.items()},prefix=[dict(root=int(z['ids'][h]),obs5=s.o5,executed4=int(s.did[4]) if s.o4 else None,natural=int(nom[h]),original=int(original[h])) for h,s in enumerate(ss)],final_commands_before_outcome=cc)
   if stage in ('trial','blind'):
    tt=packets[k][gen][0];ll=np.arange(len(u));ci=obs_code[gen];pi=tt['pi'];Q={};idx=packets[k][gen][1]['fake_code']
    for nm,method in [('live','process'),('end_live','end'),('early_direct','early')]:
     Q[nm+'_pt']=tt['term'][method][ll,ci] if method!='early' else tt['term'][method][:,0]
    Q['open_pt']=np.einsum('nc,ncaz->naz',pi,tt['term']['process']);Q['sampled_pt']=tt['term']['process'][ll,idx];Q['live_f']=tt['fact']['process'][ll,ci];Q['open_f']=np.einsum('nc,ncazt->nazt',pi,tt['fact']['process']);Q['code_prior_freq']=Ms[k,gen].dist;npz(d/(k+'_forecast_before_terminal.npz'),**Q)
  put(d/'received_then_committed.json',receipt)
  with gzip.open(d/'actual.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log,gzip.open(d/'reference.jsonl.gz','xt',encoding='utf8',compresslevel=1) as refout:
   nn=Native(W,refout);cache={};reference={};nex=0;st=0
   def act(k,h,a):
    nonlocal nex,st
    ky=(k,h,int(a))
    if ky not in cache:
     orig=sessions[k][h];s=orig if orig is not None else Session(W,Z[k],h,old[k][1][h]);pn=receipt[k]['prefix'][h];assert s.o5==pn['obs5'] and (s.o4 is None or s.did[4]==pn['executed4']);sessions[k][h]=None;nex+=1;rec,p=s.finish(nex,k,int(a),log);cache[ky]=(rec,p);st+=len(p)
    return cache[ky]
   for k,z in Z.items():
    rr=[];cc=commands[k]
    for h in range(len(z['ids'])):
     re=nn.run(k,z,h,'reference','reference')[0];reference[k,h]=re;q,_=act(k,h,cc['ret'][h]);rr.append(dict(h=h,root=int(z['ids'][h]),prior=re,service=q,failed=not bool(q['bit']&int(z['g'][h]))))
    future[k]=rr
   put(d/'ordinary_service.json',future)
   if stage=='discover':
    for k,z in Z.items():
     gr=packets[k][gen];pi=gr[0]['pi'];xx=gr[0]['u']['process'];avg=np.einsum('nc,nca->na',pi,xx);co=receipt[k]['actual_code'][str(gen)];ord0=[h for h in old[k][3] if co[h]>=0];N=min(C['paid'],len(ord0));scheduled=ord0[:(N+3)//4];rows=[dict(h=h,late=int(old[k][4][h]),why='scheduled') for h in scheduled];seen=set(scheduled);ls=[]
     for h in ord0:
      if h in seen or not future[k][h]['failed']:continue
      # Locate the action whose expected consequences changed most when the *actual* cue arrived. Exclude the identical natural request in a diagnostic probe.
      w=np.abs(xx[h,co[h]]-avg[h]);nom=receipt[k]['prefix'][h]['natural'];w=w.copy();w[nom]=-1;a=int(w.argmax());ls.append((float(w[a]),h,a))
     for _,h,a in sorted(ls,reverse=True):
      if len(rows)>=N:break
      rows.append(dict(h=h,late=a,why='own_failure_response'));seen.add(h)
     for h in ord0:
      if len(rows)>=N:break
      if h not in seen:rows.append(dict(h=h,late=int(old[k][4][h]),why='scheduled_fill'));seen.add(h)
     paid[k]=rows
    put(d/'personal_trials_before_action.json',paid)
    for k,z in Z.items():
     ss=[];rr=[]
     for item in paid[k]:
      h=item['h'];a=item['late'];nom=receipt[k]['prefix'][h]['natural'];base,tb=act(k,h,nom);alt,ta=act(k,h,a);ref=reference[k,h];ss.append(make(z,h,old[k][1][h],a,ref['bit'],(base['bit'],tb),(alt['bit'],ta)));rr.append(dict(h=h,a=a,base=base,alternative=alt,ref=ref));cost[k+'/paid_logical_steps']+=ref['steps']+base['steps']+alt['steps'];cost[k+'/pairs']+=1
     if ss:vv=packt(ss);D[k]=merg(D[k],vv);npz(d/(k+'_personal.npz'),**vv)
     evidence[k]=rr
    put(d/'physical_trials.json',evidence)
   else:
    stats={};ret2={}
    for k,z in Z.items():
     q=Counter();branches=[];cc=commands[k];live=[p['obs5'] is not None for p in receipt[k]['prefix']]
     for h,b in enumerate(live):
      aset=(range(4) if b else [-3]) if ph!='practice' else set(v[h] for v in cc.values());B0=reference[k,h]['bit'];rs={int(a):act(k,h,int(a))[0] for a in aset};values={a:signed(B0,e['bit'],z['g'][h]) for a,e in rs.items()};row={nm:values[aa[h]] for nm,aa in cc.items()};q.update(row);branches.append(dict(h=h,root=int(z['ids'][h]),branches=rs,issued=row))
     evidence[k]=branches;stats[k]=dict(q)
     if stage=='audition':
      take=q['live']>q['ret'];ret2[k]=dict(yes=take,old=ret[k]);ret[k]=('live',gen) if take else ret[k]
     if ph=='trial':best=max(('original','ret','open','live'),key=q.get);chosen[k]=tuple(plan[k][best]);ret2[k]=dict(option=best,selected=chosen[k])
    put(d/'whole_policy_realizations.json',evidence);put(d/'retention_after_real_trial.json',dict(sums=stats,change=ret2))
   cost.update(episodes=nex+nn.n,steps=st+nn.steps,reference=nn.n,reference_steps=nn.steps,live_sessions=nex,live_steps=st)
  put(d/'cost.json',cost);total.update(cost)
 put(out/'end.json',dict(source=i,ret=ret,selected=chosen,cost=total));return i
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;s=time.monotonic();p=js(ROOT/'signed_contract.json');C=js(ROOT/'run1/start.json')['cfg'];C.update(p);C['phases']=p['origins'];r=ROOT/('signed_wire1' if w else 'signed1');r.mkdir()
 if w:C.update(sources=[3],epochs=16,codes=5,stages=3,interim_panel=1,paid=8,starts=C['wire_starts'],phases=dict(practice=220,trial=250,blind=250),blind_panels=1,workers=1)
 put(r/'start.json',dict(cfg=C,pins={f:filehash(ROOT/f) for f in ('SIGNED_MODEL.md','signed_contract.json','signed395.py','signed_head395.py','react395.py','receipt_data395.py','receipt_net395.py','ports395.py')},archive={str(i)+k:filehash(ROOT/'timing_history'/(str(i)+k+'.npz')) for i in C['sources'] for k in K}));ok=False
 try:
  with ProcessPoolExecutor(max_workers=C['workers']) as pp:
   for i in pp.map(job,[(i,C,r) for i in C['sources']]):print('source',i,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,wall_seconds=time.monotonic()-s))
if __name__=='__main__':main()

