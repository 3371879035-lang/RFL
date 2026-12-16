from scope397b import *
def public_rule(z,lib,prior):
 v=View(z,lib,prior);best=[max(p,key=s.get) for p,s in zip(v.options,v.val)];ac=[apply(v.program[a],z['x'][h],int(z['base'][h]),z['legal'][h]) for h,a in enumerate(best)];return np.asarray([x[0] for x in ac],int),[x[1] for x in ac]
class Physical:
 def __init__(self,W,k,z,b,rules,think,old,log,ref):
  self.W,self.k,self.z,self.b,self.rules,self.th,self.old=W,k,z,b,rules,think,old;self.log=log;self.nn=Native(W,ref);self.pfx={};self.ss={};self.ends={};self.refs={};self.steps=0
 def reference(self,h):
  if h not in self.refs:self.refs[h]=self.nn.run(self.k,self.z,h,'reference','reference')[0]
  return self.refs[h]
 def fetch(self,req):
  req=sorted(set((int(h),int(code)) for h,code in req))
  def us(code):return (code//2,code%2) if code<8 else (code-8,2)
  needs=sorted(set((h,us(code)[0]) for h,code in req if (h,us(code)[0]) not in self.pfx));live=[];inp=[]
  for h,u in needs:
   assert self.z['legal'][h,u];s=Session(self.W,self.z,h,u);self.ss[h,u]=s;cur=self.th.current(self.z,h,u,s);self.pfx[h,u]=dict(root=int(self.z['ids'][h]),o4=s.o4,o5=s.o5,submitted=u,did=s.did[4] if s.o4 else None,nat=s.o5[9] if s.o5 else -3,resp=-3,old=-3)
   if cur is not None:live.append((h,u));inp.append(cur)
  if live:
   z0=self.th.actual(inp);vv=np.einsum('nam,am->na',z0['v'],self.old.w)
   for t,(h,u) in enumerate(live):
    f=self.pfx[h,u];a=int(vv[t].argmax());f['resp']=a if vv[t,a]>vv[t,f['nat']] else f['nat'];f['old']=int(later(self.rules[h],zx(self.z['x'][h],f['o4'],f['o5'],u,f['did']),f['nat']))
  for h,u in needs:write(self.log,['receipt_menu',self.k,h,u,self.pfx[h,u]])
  out={}
  for h,code in req:
   u,s=us(code);f=self.pfx[h,u];a=f[('nat','resp','old')[s]];idx=h,u,a
   if idx not in self.ends:
    sess=self.ss[h,u];sess=sess if sess is not None else Session(self.W,self.z,h,u);self.ss[h,u]=None;assert sess.o5==f['o5'];v,_=sess.finish(len(self.ends)+1,self.k,a,self.log);self.ends[idx]=v;self.steps+=v['steps']
   out[h,code]=self.ends[idx]
  return out
 def cases(self,hv):
  req=[]
  for h,v in hv:
   b=int(self.b[h]);req.extend([(h,2*b),(h,2*v),(h,2*b+1),(h,2*v+1)])
  ends=self.fetch(req);rows={}
  for h,v in hv:
   b=int(self.b[h]);ref=self.reference(h);ans=[ends[h,t] for t in (2*b,2*v,2*b+1,2*v+1)];rows[h,v]=dict(h=int(h),root=int(self.z['ids'][h]),b=b,v=int(v),g=int(self.z['g'][h]),B=ref['bit'],c=ans[0]['bit'],N=ans[1]['bit'],L=ans[2]['bit'],R=ans[3]['bit'],ref=ref['id'],ids=[e['id'] for e in ans],steps=int(ref['steps']+sum(t['steps'] for t in ans)),early_did=[self.pfx[h,u]['did'] for u in (b,v)])
  return rows
def mkrow(x,c):return (x,c['v'],c['b'],c['g'],c['c'],c['B'],c['N'],c['L'],c['R'],c['root'])
def design(z,b,C,rng):
 n=len(b);order=rng.permutation(n);ia,ib=int(.36*n),int(.83*n);src,wt,service=order[:ia],order[ia:ib],order[ib:];tickets=[]
 for xs,ys in zip(np.array_split(src,C['pairs']),np.array_split(wt,C['pairs'])):
  opts=[]
  for h in xs:
   if not z['reach'][h]:continue
   for v in rng.permutation(np.flatnonzero(z['legal'][h]&(np.arange(4)!=b[h]))):
    good=ys[z['reach'][ys]&(b[ys]==b[h])&(z['g'][ys]==z['g'][h])&z['legal'][ys,v]]
    if len(good):opts.append((int(h),int(v),list(map(int,good))))
  if not opts:continue
  useful=[r for r in opts if len(r[2])>=2] or opts;rnd=useful[int(rng.integers(len(useful)))];tickets.append(dict(opts=useful,scheduled=rnd))
 return src,wt,service,tickets
def src_choice(opts,c0,q):
 def value(t):
  h,v,_=t;c=c0[h];b=q['b'][h];vals=get3(q['cond'][:,:,c],h,b,v);pos=get3(q['win'][:,:,c],h,b,v)
  # Prefer a plausible repair of this observed failure; ties go to the already shuffled order.
  return float(np.max(pos+np.maximum(vals,0)/2))
 return max(opts,key=value)
def priority(old,new):
 lo=np.c_[np.zeros(len(old)),old];hi=np.c_[np.zeros(len(new)),new];v=.5*(lo.max(1)+hi.max(1))-(.5*(lo+hi)).max(1)
 return np.maximum(0,v),np.mean(np.abs(old-new),axis=1)
def pickw(ag,q,tab,h,v,js0,m):
 ids=np.array(js0,int);b=int(q['b'][h]);orig=partsvec(tab[ids],b,v);f,w,dc=ag.transfer(q,ids,m);updated=orig+dc;iv,div=priority(orig,updated);near=-np.mean(((q['x'][ids]-q['x'][h])/ag.sd)**2,axis=1)
 ix=int(np.lexsort((near,div,iv))[-1]);baseline=int(np.argmax(near));return ix,baseline,dict(eligible=js0,prior=orig.tolist(),updated=updated.tolist(),gate=w.tolist(),features=f.tolist(),value=iv.tolist(),disagreement=div.tolist(),near=near.tolist())
def freeze_pop(o):return copy.deepcopy(o.net.state_dict())
def pop_from(o,x,st):
 with torch.no_grad():
  return probs(torch.func.functional_call(o.net,st,tensor(o.norm(x))))
class Study:
 def __init__(self,i,C,r):
  self.i=i;self.C=C;self.W=World(i,C,r);self.d=self.W.d;self.th={k:Think(i,k,js(PRE/'fork2/start.json')['cfg']) for k in K};self.old={k:Route396(self.th[k],i,k,'ordinary') for k in K};self.lib=js(LAST/'app1'/str(i)/'library.json');self.prior={k:init394(i,k)['augmented'] for k in K};self.pop={};self.ag={};self.ret={};self.stash={};self.selected={};meta={}
  for k in K:
   xx,yy,ids=initial(i,k);seed=C['seed']+i*137+13*int(k=='T');self.pop[k]=Ordinary(xx,yy,C,seed);meta[k]=dict(rows=len(yy),roots=ids)
   for role in ARMS:self.ag[k,role]=Agent(self.pop[k],C,seed);self.ret[k,role]='natural'
  put(self.d/'prior_ordinary.json',meta);self.states={};self.snap('initial',0)
 def snap(self,label,count):
  save={};self.states[label]={}
  for k in K:
   pop=freeze_pop(self.pop[k]);save[k+'/passive']=pop
   for role in ARMS:
    key=k+'/'+role;v=self.ag[k,role].compress();save[key]=v;self.states[label][k,role]=(v,pop)
  torch.save(save,self.d/(label+'.pt'));put(self.d/(label+'_retained.json'),dict(waves=count,ids={k+'/'+s:v for (k,s),v in self.ret.items()}))
 def durable(self):
  pop={k:dict(net=freeze_pop(o),opt=o.opt.state_dict(),x=np.array(o.x),y=np.array(o.y),mu=o.mu,sd=o.sd,rng=o.rng.bit_generator.state) for k,o in self.pop.items()};learner={k+'/'+r:dict(model=o.compress(),opt=o.opt.state_dict(),gate_opt=o.go.state_dict(),training_rows=o.rows,transport_rows=o.pre,rng=o.rng.bit_generator.state,fit_n=o.fit_n) for (k,r),o in self.ag.items()}
  torch.save(dict(population=pop,learners=learner,retention=self.ret,selection=self.selected,recipes=self.stash),self.d/'continue_state.pt')
 def snapchoice(self,k,role,key):self.stash[key]=(self.ag[k,role].compress(),freeze_pop(self.pop[k]))
 def panel(self,ph,j):
  C=self.C;practice=ph=='practice';stage='audition' if practice and j%C['cycle']==C['cycle']-1 else 'learn' if practice else ph;sz=C['pool'] if stage=='learn' else C['hold'] if ph=='blind' else C['challenge'];Z,_,d,up,sc=self.W.panel(ph,j,sz);cost=Counter({'up/'+n:int(v) for n,v in up.items()});cost.update(sc);fits={}
  if stage=='learn' and j and j%C['cycle']==0:
   for k in K:
    p=self.pop[k];fits[k+'/passive']=dict(n=len(p.y),loss=p.fit())
    for role in ARMS:fits[k+'/'+role]=self.ag[k,role].fit(j)
   put(d/'consolidated_before_acting.json',fits)
   self.snap('generation_'+str(j),j);self.states.pop('generation_'+str(j))
  fs={};packs={};Q={};pol={};acts={};books={};split={};xx={};bases={};rules={};vtab={};bag={};rnd={};chron={}
  for k,z in Z.items():
   b,rule=public_rule(z,self.lib[k],self.prior[k]);bases[k]=b;rules[k]=rule;x=xx[k]=X(z,b);o=self.pop[k];pp=o.predict(x);R={};qall={};tabs={};nm={'natural':2*b,'fixed_live':2*b+1,'original':8+b};slot=np.arange(len(b))
   for role in ARMS:
    ag=self.ag[k,role];q=qall[role]=ag.forward(x,b,z['g'],pp);allv,v=ag.policy(q);tabs[role]=allv;R[role+'/candidate']=action(allv,z,b);R[role+'/no_message']=action(q['proper'],z,b);R[role+'/purchase_mix']=action(q['biased']+allv-v,z,b);R[role+'/direct']=action(q['direct'],z,b);R[role+'/global']=action(q['pooled'],z,b)
   needold=stage!='learn' or any(self.ret[k,s]=='old_constant' for s in ARMS)
   if needold:
    H=self.th[k].forecast(z,b);ea,_=self.old[k].choices(z,b,H,phi(z,H),'constant');nm['old_constant']=2*ea+1
   poolkeys={}
   def pick(id0):
    if id0 in nm:return nm[id0]
    if id0 not in poolkeys:
     st,pa=self.stash[id0];ag=Agent.restore(st,o,C);qt=ag.forward(x,b,z['g'],pop_from(o,x,pa));poolkeys[id0]=action(qt['pooled'] if '_global_' in id0 else ag.policy(qt)[0],z,b)
    return poolkeys[id0]
   for role in ARMS:
    R[role+'/retained']=pick(self.ret[k,role])
    if ph=='blind':
     R[role+'/selected']=pick(self.selected[k,role])
     for n,sn in self.states.items():
      st,pa=sn[k,role];m=Agent.restore(st,o,C);qt=m.forward(x,b,z['g'],pop_from(o,x,pa));R[role+'/'+n]=action(m.policy(qt)[0],z,b)
   bag[k]={**nm,**R};Q[k]=qall;vtab[k]=tabs;rg=rnd[k]=np.random.default_rng(C['lottery']+2399*self.i+379*j+19*int(k=='T')+{'practice':0,'trial':110003,'blind':210829}[ph]);data=dict(x=x,b=b,goal=z['g'],roots=z['ids'],legal=z['legal'],reach=z['reach'],passive=pp,**bag[k])
   for role,q in qall.items():
    data.update({role+'/'+nm1:el.astype('f') for nm1,el in [('condition',q['cond']),('win',q['win']),('bought',q['purchase']),('base',q['proper']),('working',tabs[role]),('direct_value',q['direct']),('global_value',q['pooled'])]})
   npz(d/(k+'_before.npz'),**data)
   if stage=='learn':
    src,wt,srv,design0=design(z,b,C,rg);split[k]=dict(src=src.tolist(),witness=wt.tolist(),service=srv.tolist(),design=design0,initial_witness_random=[float(rg.random()) for t in design0])
  put(d/'plans_before_outcomes.json',dict(stage=stage,ret={k+'/'+s:v for (k,s),v in self.ret.items()},split=split,selection={k+'/'+s:v for (k,s),v in self.selected.items()} if ph=='blind' else {}))
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as al,gzip.open(d/'references.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rf:
   phys={k:Physical(self.W,k,z,bases[k],rules[k],self.th[k],self.old[k],al,rf) for k,z in Z.items()}
   if stage=='learn':
    first={};c0={};service={};picks={};observed={};args={};offers={};witnessdata={};results={};additions={}
    for k,z in Z.items():
     f=phys[k];b=bases[k];s=split[k];ids=s['src'];paid=f.fetch([(h,2*b[h]) for h in ids]);cc=c0[k]={h:paid[h,2*b[h]]['bit'] for h in ids};first[k]=[dict(h=h,root=int(z['ids'][h]),bit=cc[h],id=paid[h,2*b[h]]['id']) for h in ids];self.pop[k].add(xx[k][ids],[cc[h] for h in ids])
     # Only actual default tasks in the preassigned source pool have been seen. No prospective witness has been queried.
     srv=s['service'];rs=f.fetch([(h,bag[k][r+'/retained'][h]) for r in ARMS for h in srv]);ss=[]
     for h in srv:
      br=f.reference(h);sv={r:rs[h,bag[k][r+'/retained'][h]] for r in ARMS};ss.append(dict(h=h,B=br,served=sv))
     service[k]=ss;vr={r:[] for r in ARMS}
     for t,ticket in enumerate(s['design']):
      candidate=ticket['scheduled'];failed=[e for e in ticket['opts'] if not (cc[e[0]]&z['g'][e[0]])];active=(j>=C['warm_waves'] and (t+j)%4!=0 and bool(failed));src=src_choice(failed,cc,Q[k]['inquire']) if active else candidate
      for role,xp in [('inquire',src),('yoked',src),('practice',candidate)]:
       h,v,ws=xp;q=Q[k][role];bv=get3(q['cond'][:,:,cc[h]],h,b[h],v);vr[role].append(dict(h=h,v=v,witness=ws,c=cc[h],pred_if_known=bv.tolist(),pred_before=get3(vtab[k][role],h,b[h],v).tolist(),why='failure' if role!='practice' and active else 'scheduled'))
     picks[k]=vr
    put(d/'ordinary.json',dict(default=first,service=service));put(d/'sources_before_intervention.json',picks);write(al,['sources_issued',{k:[[t['h'],t['v']] for t in picks[k]['inquire']] for k in K}])
    for k,z in Z.items():
     b=bases[k];f=phys[k];s=split[k];allfirst=f.cases([(t['h'],t['v']) for v in picks[k].values() for t in v]);wr={};sources={};ins={};opts={}
     for role in ARMS:
      ag=self.ag[k,role];q=Q[k][role];tab=vtab[k][role];wrs=[];gg=[];xs=[]
      for t,tk in enumerate(picks[k][role]):
       h,v,ids=tk['h'],tk['v'],tk['witness'];c=allfirst[h,v];assert c['c']==tk['c'];m=ag.message(q,h,v,c);ix,near,info=pickw(ag,q,tab,h,v,ids,m);r0=int(s['initial_witness_random'][t]*len(ids));sel=ix if role=='inquire' and tk['why']=='failure' else r0;site=ids[sel];wrs.append(dict(source=h,v=v,chosen=site,near_before_receipt=ids[near],random_before_receipt=ids[r0],if_used_receipt=ids[ix],why=tk['why'],prior_before=q['pop'][site].tolist(),**info));gg.append(c);xs.append((m,sel))
      wr[role]=wrs;sources[role]=gg;ins[role]=xs
     offers[k]=wr;observed[k]=sources;args[k]=ins
    put(d/'source_actual_facts.json',observed);put(d/'witness_chosen_before_its_outcome.json',offers);write(al,['witnesses_issued',{k:{r:[[t['chosen'],t['v']] for t in v] for r,v in offers[k].items()} for k in K}])
    for k,z in Z.items():
     b=bases[k];f=phys[k];ans=f.cases([(t['chosen'],t['v']) for vv in offers[k].values() for t in vv]);res={};addn={}
     for role in ARMS:
      ag=self.ag[k,role];q=Q[k][role];a0=[];s0=[];n0=len(ag.rows)
      for t,(tar,src,proc) in enumerate(zip(offers[k][role],observed[k][role],args[k][role])):
       m,sel=proc;h,v=tar['chosen'],tar['v'];new=ans[h,v];assert src['root']!=new['root'] and (src['b'],src['g'],src['v'])==(new['b'],new['g'],new['v']);assert h in split[k]['witness'] and src['h'] in split[k]['src'];y=[dy(new['B'],new['c'],new[n],new['g']) for n in ('N','L','R')];base=get3(q['proper'],h,b[h],v);ag.pre.append((np.array(tar['features'][sel]),m['err'].copy(),base,y));ag.store(mkrow(xx[k][src['h']],src));ag.store(mkrow(xx[k][h],new));ag.mem.append(m);s0.append(m['root']);a0.append(dict(actual=new,real_delta=y,source_delta=m['actual'].tolist(),source_residual=m['err'].tolist(),pred_base=base.tolist()))
       cost[k+'/'+role+'/case_steps']+=src['steps']+new['steps'];cost[k+'/'+role+'/pairs']+=1
      res[role]=a0;addn[role]=dict(before=n0,after=len(ag.rows),live_source=len(ag.mem),retired_into_fit=ag.fit_n)
     results[k]=res;additions[k]=addn
    put(d/'witness_actual_and_update.json',dict(receipts=results,training=additions))
   else:
    chosen={};events={};whole={}
    for k,z in Z.items():
     f=phys[k];b=bases[k];cc=bag[k];N=len(b);needed=[(h,code[h]) for code in cc.values() for h in range(N)]
     if ph in ('trial','blind'):needed.extend((h,2*int(v)+s) for h in range(N) for v in (np.flatnonzero(z['legal'][h]) if z['reach'][h] else [b[h]]) for s in (0,1))
     ep=f.fetch(needed);rs=[];sums=Counter()
     for h in range(N):
      B0=f.reference(h);ar={int(c):t for (h0,c),t in ep.items() if h==h0};yy={n:uof(B0['bit'],ar[int(code[h])]['bit'],z['g'][h]) for n,code in cc.items()};sums.update(yy);rs.append(dict(root=int(z['ids'][h]),B=B0,actual=ar,score=yy))
     rr={}
     if ph!='blind':
      for role in ARMS:
       keep=self.ret[k,role];menu=[role+'/retained','natural','original','fixed_live','old_constant',role+'/global',role+'/candidate'];nm=max(menu,key=sums.get)
       if nm.endswith('/candidate'):
        key=f'{k}_{role}_candidate_{ph}{j:04}';self.snapchoice(k,role,key);newid=key
       elif nm.endswith('/global'):
        # Freeze the same fixed-effect program that was actually trialed.
        key=f'{k}_{role}_global_{ph}{j:04}';mm=self.ag[k,role];self.stash[key]=(mm.compress(),freeze_pop(self.pop[k]));newid=key
       elif nm.endswith('/retained'):newid=keep
       else:newid=nm
       if ph=='trial':self.selected[k,role]=newid
       else:self.ret[k,role]=newid
       rr[role]=dict(before=keep,option=nm,after=newid)
     events[k]=rs;whole[k]=dict(sums=dict(sums),choice=rr)
    put(d/'physically_played_programs.json',events);put(d/'whole_trial_decision.json',whole)
   for k,f in phys.items():
    assert all(s is None for s in f.ss.values());cost.update(episodes=len(f.ends)+f.nn.n,steps=f.steps+f.nn.steps,acting=len(f.ends),reference=f.nn.n)
  put(d/'cost.json',dict(stage=stage,counts=cost));return stage,dict(cost)

