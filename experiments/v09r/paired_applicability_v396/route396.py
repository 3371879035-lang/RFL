from relative396 import *
import argparse,time
ROLES=('directed','ordinary')
MODES=('full','fixed_early','unlearned_cost','constant','half','relative')
def go(arg):
 i,C,r=arg;W=World(i,C,r);d0=W.d;T={k:Think(i,k,C) for k in K};L=js(LAST/'app1'/str(i)/'library.json');prior={k:init394(i,k)['augmented'] for k in K};A={(k,role):Route396(T[k],i,k,role) for k in K for role in ROLES};ret={(k,n):'frozen' for k in K for n in ROLES};selection={};book={};total=Counter()
 put(d0/'learned_route.json',{k+'/'+role:dict(rows=len(obj.train_ids),roots=obj.train_ids,models={n:c.tolist() for n,c in obj.a360.items()},old_co=obj.co.tolist(),w=obj.w.tolist()) for (k,role),obj in A.items()})
 for ph,j in [('practice',jj) for jj in range(C['stages'])]+[('trial',0)]+[('blind',h) for h in range(C['blind_panels'])]:
  stage='audition' if ph=='practice' and j==C['mid'] else 'discover' if ph=='practice' else ph;Z,_,d,up,sc=W.panel(ph,j,C['pool'] if stage=='discover' else C['hold'] if ph=='blind' else C['challenge']);cost=Counter({'up/'+k:int(v) for k,v in up.items()});cost.update(sc);state={};all0={};receipts={};required={};ff={};baseactions={};far={};Ws={};patch={};refs={};ords={};evs={};retinfo={};quad={};tickets={};conds={}
  for k,z in Z.items():
   V=View(z,L[k],prior[k]);ops=[max(q,key=s.get) for q,s in zip(V.options,V.val)];ac=[apply(V.program[a],z['x'][h],int(z['base'][h]),z['legal'][h]) for h,a in enumerate(ops)];u=np.array([x[0] for x in ac]);rules=[v[1] for v in ac];H=T[k].forecast(z,u);fm=phi(z,H);baseactions[k]=(u,rules);far[k]=(H,fm);q0={n:u.copy() for n in ('natural','original','frozen')};weights={};which={};fit={}
   for role in ROLES:
    obj=A[k,role];fit[role]=dict(w=obj.w.tolist(),wrong=obj.reverse.tolist(),co=obj.co.tolist() if obj.co is not None else None,experiences=len(obj.Y));en={role+'/retained':ret[k,role]}
    if stage!='discover':en.update({role+'/'+mode:('current',mode) for mode in MODES})
    if ph=='blind':en[role+'/selected']=selection[k,role]
    for nm,identity in en.items():
     if isinstance(identity,tuple):
      ins,mode=obj,identity[1]
     elif identity in ('natural','original','frozen'):
      q0[nm]=u.copy();which[nm]=identity;continue
     else:ins,mode=book[identity]
     ea,ww=ins.choices(z,u,H,fm,mode);q0[nm]=ea;weights[nm]=ww.copy();which[nm]=mode
   for nm in ('natural','original','frozen'):which[nm]=nm
   for nm,ea in q0.items():assert np.all(z['legal'][np.arange(len(u)),ea])
   ff[k]=q0;Ws[k]=weights;state[k]=which;req={(h,int(aa[h])) for aa in q0.values() for h in range(len(u))}
   if ph=='blind' or ph=='trial':req.update((h,int(a)) for h in range(len(u)) if z['reach'][h] for a in np.flatnonzero(z['legal'][h]))
   required[k]=req;targets={role:ret[k,role] for role in ROLES};all0[k]=dict(early={nm:aa.tolist() for nm,aa in q0.items()},recipe=which,ret=targets,selected={role:selection[k,role] for role in ROLES} if ph=='blind' else {},fit=fit);np.savez_compressed(d/(k+'_before_upstream.npz'),pi=H['p'].astype('f'),expected_base=H['base'].astype('f'),d=H['d'].astype('f'),F=H['f'].astype('f'),side=H['side'].astype('f'),original_early=u)
  put(d/'issued_early.json',dict(stage=stage,plans=all0))
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log,gzip.open(d/'references.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rf:
   NN=Native(W,rf);cache={};pref0={};obs={};actuals={};cum=0;scope={}
   def add(k,req):
    need=sorted(q for q in req if (k,*q) not in obs);live=[];rr=[]
    for h,u0 in need:
     u0=int(u0);s=Session(W,Z[k],int(h),u0);pref0[k,h,u0]=s;o=T[k].current(Z[k],h,u0,s);z=dict(root=int(Z[k]['ids'][h]),o4=s.o4,o5=s.o5,exec4=s.did[4] if s.o4 is not None else None,nat=s.o5[9] if s.o5 else -3);obs[k,h,u0]=z
     if o is not None:live.append((k,h,u0));rr.append(o)
    if rr:
     t=T[k].actual(rr)
     for v,key in enumerate(live):actuals[key]={nm:p[v] for nm,p in t.items()}
   def act(k,h,u,a):
    nonlocal cum
    h,u,a=map(int,(h,u,a));ky=k,h,u,a
    if ky not in cache:
     ss=pref0[k,h,u];ss=ss if ss is not None else Session(W,Z[k],h,u);assert obs[k,h,u]['o5']==ss.o5;pref0[k,h,u]=None
     rec,tr=ss.finish(len(cache)+1,k,a,log);cache[ky]=(rec,tr);cum+=rec['steps']
    return cache[ky][0]
   for k,z in Z.items():
    add(k,required[k]);u0,rules=baseactions[k];cc={};pre=[]
    for (h,ui) in sorted(required[k]):
     s=obs[k,h,ui];pre.append(dict(h=h,u=ui,**s))
    for nm,ea in ff[k].items():
     result=[]
     for h,ui in enumerate(ea):
      ob=obs[k,h,ui];nom=ob['nat'];what=state[k][nm]
      if nom==-3:a=-3
      elif what=='natural':a=nom
      elif what=='original':a=later(rules[h],zx(z['x'][h],ob['o4'],ob['o5'],ui,ob['exec4']),nom)
      elif what=='frozen':
       val=actuals[k,h,ui]['prior'];a=int(np.argmax(val)) if val.max()>0 else nom
      else:
       val=np.einsum('am,am->a',actuals[k,h,ui]['v'],Ws[k][nm]);a=int(val.argmax()) if val.max()>val[nom] else nom
      result.append(a)
     cc[nm]=result
    patch[k]=cc;receipts[k]=dict(prefix=pre,asked=cc)
   put(d/'late_before_service.json',receipts)
   for k,z in Z.items():
    sr=[];fail={role:[] for role in ROLES}
    for h in range(len(z['g'])):
     ref=NN.run(k,z,h,'reference','reference')[0];refs[k,h]=ref;used={}
     for role in ROLES:
      nm=role+'/retained';used[role]=q=act(k,h,ff[k][nm][h],patch[k][nm][h]);fail[role].append(not bool(q['bit']&int(z['g'][h])));cost[k+'/'+role+'/service_steps']+=q['steps']
     standard=act(k,h,int(ff[k]['natural'][h]),patch[k]['natural'][h]);cost[k+'/ordinary_natural_steps']+=standard['steps'];sr.append(dict(root=int(z['ids'][h]),ref=ref,actual=used,natural=standard))
    ords[k]=sr;scope[k]=fail
   put(d/'service.json',ords)
   if stage=='discover':
    for k,z in Z.items():
     H,fm=far[k];sel={};N=len(z['g']);rng=np.random.default_rng(C['seed']+i*193+int(k=='T')*37+311*j);elig=np.flatnonzero(z['reach']&(z['legal'].sum(1)>1));ordering=rng.permutation(elig);R=min(len(elig),C['pairs'])
     for role in ROLES:
      ac=ff[k][role+'/retained'];w=A[k,role].w;scored={};rnd={}
      for h in ordering:
       prop=all_tests(H,w,ac,z['legal'],h);scored[h]=max(prop);rnd[h]=prop[int(rng.integers(len(prop)))]
      sched=list(ordering[:(R+3)//4]);remaining=[h for h in ordering if h not in set(sched)];targ=sorted([h for h in remaining if scope[k][role][h]],key=lambda h:scored[h][0],reverse=True)[:R-len(sched)] if role=='directed' else [];ids=sched+targ;ids+=( [h for h in remaining if h not in set(targ)][:R-len(ids)] );ss=[]
      for h in ids:
       info,v,a=scored[h] if h in targ else rnd[h];u=int(ac[h]);opts0=[u,int(v)];ss.append(dict(h=int(h),root=int(z['ids'][h]),u=opts0,a=int(a),why='failure_inquiry' if h in targ else 'scheduled' if h in sched else 'ordinary',conditional_information=info,w=w[a].tolist(),imagined=H['f'][h,opts0,a].tolist(),anticipated_adv=H['d'][h,opts0,a].tolist(),pre_baseline=H['base'][h,opts0].tolist(),imagined_highside=H['side'][h,opts0,a].tolist()))
      sel[role]=ss
     tickets[k]=sel
    put(d/'questions_before_fork.json',tickets)
    # Only after precommitting the origin, changed earlier action and common downstream amendment may the alternative physical receipt be inspected.
    for k in K:
     comps={}
     for role in ROLES:
      xs=[];add(k,{(s['h'],u) for s in tickets[k][role] for u in s['u']})
      for t in tickets[k][role]:
       h=t['h'];a=t['a'];s0=[];pd=[];vv=[];news=[]
       for u in t['u']:
        ob=obs[k,h,u];s0.append(ob);q=actuals.get((k,h,u));pd.append(q['p'][a] if q is not None else np.broadcast_to(EYE9[4],(M,9)));vv.append(q['v'][a] if q is not None else np.zeros(M));news.append(int(q['side'][a]) if q is not None else None)
       xs.append(dict(h=h,u=t['u'],a=a,public=s0,p=np.array(pd).tolist(),v=np.array(vv).tolist(),which_side=news))
      comps[role]=xs
     conds[k]=comps
    put(d/'before_four_outcomes.json',conds)
    for k,z in Z.items():
     H,fm=far[k];res0={}
     for role in ROLES:
      vs=A[k,role];results=[]
      for t,pred in zip(tickets[k][role],conds[k][role]):
       h=t['h'];a=t['a'];u,v=t['u'];rr=refs[k,h];b=rr['bit'];g=z['g'][h];seen=[];y=[];qv=[];fe=[];nat=[];trls=[]
       for e in (u,v):
        nom=obs[k,h,e]['nat'];bb=act(k,h,e,nom);aa=act(k,h,e,a if nom>=0 else -3);ix=b*16+bb['bit']*4+aa['bit'];y.append(uof(b,aa['bit'],g)-uof(b,bb['bit'],g));fe.append(int(DEL[ix]));nat.append(uof(b,bb['bit'],g));trls.append([bb,aa])
       kap=nat[1]-nat[0];delta=y[1]-y[0];tru=kap+delta;assert tru==uof(b,trls[1][1]['bit'],g)-uof(b,trls[0][1]['bit'],g);w0,w1,o=vs.learn(dict(t,true_kappa=kap),np.asarray(pred['p']),fe,fm[h,v]-fm[h,u],H['base'][h,v]-H['base'][h,u]);cost[k+'/'+role+'/probe_steps']+=rr['steps']+sum(q['steps'] for row in trls for q in row);cost[k+'/'+role+'/quartets']+=1
       results.append(dict(h=h,b=b,branches=trls,F=fe,gains=y,kappa=kap,interaction=delta,whole=tru,before=w0.tolist(),after=w1.tolist(),likelihood=o.tolist()))
      vs.consolidate();res0[role]=results
     evs[k]=res0
    put(d/'experienced_quartets.json',evs)
   else:
    for k,z in Z.items():
     scr=Counter();rows=[]
     for h,root in enumerate(z['ids']):
      b=refs[k,h]['bit'];g=z['g'][h];act0={(int(ff[k][n][h]),int(patch[k][n][h])) for n in ff[k]}
      if ph in ('trial','blind'):
       for u in [int(v) for (hh,v) in required[k] if hh==h]:
        late=range(4) if obs[k,h,u]['nat']>=0 else [-3];act0.update((u,a) for a in late)
      branches={f'{u}/{a}':act(k,h,u,a) for u,a in sorted(act0)};val={n:uof(b,branches[f'{aa[h]}/{patch[k][n][h]}']['bit'],g) for n,aa in ff[k].items()};scr.update(val);rows.append(dict(h=h,root=int(root),branches=branches,values=val))
     used={}
     if ph!='blind':
      for role in ROLES:
       best=max((role+'/retained','natural','original','frozen',role+'/fixed_early',role+'/full',role+'/constant',role+'/relative'),key=scr.get);old=ret[k,role]
       if best in (role+'/full',role+'/fixed_early',role+'/constant',role+'/relative'):
        name=f'{k}/{role}/{ph}{j:03}/{best.split("/")[-1]}';book[name]=(clone(A[k,role]),best.split('/')[-1])
       elif best==role+'/retained':name=old
       else:name=best
       if ph=='trial':selection[k,role]=name
       else:ret[k,role]=name
       used[role]=dict(best=best,id=name,old=old)
     quad[k]=rows;retinfo[k]=dict(scores=scr,retain=used)
    put(d/'real_programs.json',quad);put(d/'tested_before_adopt.json',retinfo)
    if ph=='trial':put(d0/'frozen_choices.json',{k+'/'+r:v for (k,r),v in selection.items()})
   assert all(v is None for v in pref0.values());cost.update(episodes=len(cache)+NN.n,steps=cum+NN.steps,live_paths=len(cache),reference=NN.n)
  put(d/'cost.json',cost);total.update(cost)
 put(d0/'end.json',dict(cost=total));return i
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;c=js(HERE/'run1/start.json')['cfg'];c.update(js(HERE/'route_contract.json'));r=HERE/('route_wire1' if w else 'route1');r.mkdir()
 if w:c.update(sources=[3],challenge=15,hold=15,blind_panels=1,workers=1,starts={'practice':4270250000,'trial':4279300000,'blind':4281600000},phases={'practice':180,'trial':230,'blind':215})
 put(r/'start.json',dict(cfg=c,pins={p:filehash(HERE/p) for p in ('relative396.py','route396.py','route_contract.json','fork_model396v2.py','data396.py','learner396.py')}));start=time.monotonic();ok=False
 try:
  with ProcessPoolExecutor(max_workers=c['workers']) as pp:
   for i in pp.map(go,[(i,c,r) for i in c['sources']]):print('source',i,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,elapsed=time.monotonic()-start))
if __name__=='__main__':main()
