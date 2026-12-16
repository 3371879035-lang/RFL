from lab393 import *
from scopes393 import Student,sub,concat
def warm(i,k):
 with np.load(H/'memory'/f'{i}.npz') as f:d={n[2:]:f[n] for n in f.files if n.startswith(k+'_')}
 ids=d['ids'];u=d['first'];xx=d['xx'];base=d['base'];menu=d['menu'];y=yscore(d['B'][:,None,None],d['bits'],d['g'][:,None,None]);delta=y-np.take_along_axis(y,base[:,:,None],2);fold=hashcode(ids,393117)%10;out={}
 for nm,ii in [('fit',fold<6),('cal',(fold>=6)&(fold<8))]:
  out[nm]=dict(x=xx[ii].reshape(-1,xx.shape[-1]),menu=menu[ii].reshape(-1,4),delta=delta[ii].reshape(-1,4))
 a=fold>=8;out['early']=dict(x=d['px'][a],p0=u[a],xx=xx[a],base=base[a],menu=menu[a],y=y[a]);return out
def projections(mod,z,ss):
 n=len(z['ids']);p0=z['p0'];p=mod.first(z['px'],p0);m=mod.predict(ss['xx'].reshape(n*2,-1),np.maximum(0,ss['base']).reshape(-1),ss['menu'].reshape(n*2,4));a=m['action'].reshape(n,2);i=np.arange(n);b=np.maximum(ss['base'],0);heads=m['head'].reshape(n,2,2)
 return dict(whole=np.c_[p,a[i,p]],fixed=np.c_[p0,a[i,p0]],earlyonly=np.c_[p,b[i,p]],freq=np.c_[p0,heads[i,p0,0]],utility=np.c_[p0,heads[i,p0,1]],actions=a,means=m['means'].reshape(n,2,4,2),pred=m['pred'].reshape(n,2,4),leaves=m['leaf'].reshape(n,2,4,2),gain=m['gain'].reshape(n,2,4,2))
class Study:
 def __init__(self,i,c,r):
  B.setup_cpu();torch.set_num_threads(1);self.c=c;self.i=i;self.r=r;self.st=Study391(i,c,r);self.d=self.st.d;self.md=glob(i);self.F={k:load_f(i,k) for k in K};self.learn={};self.keep={};self.credit=Counter();self.sel={};self.gens=Counter();self.probes=defaultdict(list)
  for j,k in enumerate(K):
   m=Student(warm(i,k),c['rows_cap'],c['seed']+i*4001+j*997);self.learn.update({(k,a):__import__('copy').deepcopy(m) for a in METH});self.keep.update({(k,a):Program() for a in METH})
  self.snap('initial')
 def snap(self,n):
  put(self.d/(n+'.json'),{k+'/'+a:dict(cur=m.state(),kept=self.keep[k,a].state(),generation=m.gen,retained_wave=self.gens.get(k+'/'+a,-1),seen={t:sum(len(s['x']) for s in li) for t,li in m.new.items()},personal=len(m.service)) for (k,a),m in self.learn.items()})
 def block(self,ph,j):
  c=self.c;s=self.st.s;sites,P,up=s.public_sites(ph,j);pr=ph=='practice';pt=(('discover' if j%8<5 else ['jury','early','check'][j%8-5]) if pr else ph);dd=self.d/f'{j:03}_{ph}';both=pt not in ('discover','jury');cost=Counter({'up/'+k:int(v) for k,v in up.items()});data={};scout={};plans={};before={};test={};zz={};families={};paid={};meas={};tasks={};diag={};rng=np.random.default_rng(c['seed']+self.i*105013+j*523+{'practice':0,'trial':873471,'blind':394897}[ph])
  with gzip.open(dd/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as raw,gzip.open(dd/'one_path.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
   lab=Lab(self.st,raw)
   for k in K:
    total=len(sites[k]['ids']);shuffle=rng.permutation(total);sw=shuffle[:c['work393']] if pr else np.array([],int);ix=shuffle[len(sw):len(sw)+c['pool393']] if pr else np.arange(total);f=self.F[k];md=self.md[k]
    work=init_views(self.st,k,sites,sw,md,f) if pr and len(sw) else None;tasks[k]=[]
    if work is not None:
     for h in range(len(sw)):
      hist={};ky=tuple(map(int,work['ky'][h]));bb,ext=lab.terminal(ky+(int(work['ab'][h,0]),-1))
      for a in ('old',)+METH:
       mod=Program() if a=='old' else self.keep[k,a];v,mem=ordinary(self.st,k,work,h,mod,f,md,log,a);hist[a]=v
       if a!='old' and mem is not None:self.learn[k,a].service.append(mem)
       cost[k+'/'+a+'/service_steps']+=v['steps'];cost[k+'/'+a+'/services']+=1
      tasks[k].append(dict(root=int(work['ids'][h]),g=int(work['g'][h]),B=bb,reference=list(ky)+( [int(work['ab'][h,0]),-1]),actual=hist))
    z=init_views(self.st,k,sites,ix,md,f);zz[k]=z;n=len(ix);ii=np.arange(n);draw=np.where(rng.integers(2,size=n)==0,z['p0'],1-z['p0']);z['draw']=draw
    for nm in ('ids','g','ab','u','role','ch','p0','px','pre','ky','draw'):before[k+'_'+nm]=z[nm]
    for a in METH:
     mu=self.learn[k,a];old=self.keep[k,a];before[k+'_'+a+'_curfirst']=mu.first(z['px'],z['p0']);before[k+'_'+a+'_keepfirst']=old.first(z['px'],z['p0'])
    if not pr:
     rnd=np.random.default_rng(c['seed']+self.i*2919+int(k=='T')*153+j*937+int(ph=='trial')*93761);audit=np.sort(rnd.choice(n,(n+11)//12,replace=False));who=rnd.integers(3,size=len(audit));before[k+'_audit']=audit;before[k+'_who']=who
     for h,pick in zip(audit,who):
      a=METH[int(pick)];v,mem=ordinary(self.st,k,z,int(h),self.learn[k,a],f,md,log,a);tasks[k].append(dict(h=int(h),arm=a,actual=v));cost['audit_sessions']+=1;cost['audit_steps']+=v['steps']
   npz(dd/'before_prefix.npz',**before)
   for k in K:
    z=zz[k];n=len(z['ids']);ii=np.arange(n);p=z['draw'];ss=lab.scout(z,self.F[k],self.md[k],[(0,1) if both else (int(b),) for b in p]);data[k]=ss;t=k+'_'
    for nm,v in ss.items():scout[t+nm]=v
    for a in METH:
     nm=k+'/'+a;m=self.learn[k,a];cp=projections(m,z,ss);kp=projections(self.keep[k,a],z,ss);families[nm]=cp,kp
     for tag,zz0 in [('current',cp),('kept',kp)]:
      for vn in (('whole','fixed','earlyonly','freq','utility','actions','pred','means','leaves') if tag=='current' else ('whole','actions')):test[t+a+'_'+tag+'_'+vn]=zz0[vn]
     bucket=nm+'/'+pt;opening=self.credit[bucket]
     if pr:
      budget=c['credit393'][pt];preview=n*(8 if both else 4);opening+=budget-preview;self.credit[bucket]=opening;cost[nm+'/allowance']+=budget;cost[nm+'/preview']+=preview
     seed=c['lottery']+j*127+self.i*3017+int(k=='T')*383
     if pt=='discover':
      h0=np.flatnonzero(ss['reach'][ii,p]);fc={v:cp[v][h0,p[h0]] for v in ('pred','means','gain')};fc['leaf']=cp['leaves'][h0,p[h0]];cards=m.ask(ss['xx'][h0,p[h0]],ss['base'][h0,p[h0]],ss['menu'][h0,p[h0]],fc,seed,a)
      for card in cards:card['h']=int(h0[card['h']])
     else:cards=[dict(h=int(h),act=-1) for h in (np.random.default_rng(seed).permutation(n) if pr else ii) if both or ss['reach'][h,p[h]]]
     plans[nm]=dict(opening=opening,plans=cards)
   npz(dd/'current_path.npz',**scout);npz(dd/'before_terminals.npz',**test);put(dd/'questions.json',plans)
   for k in K:
    z=zz[k];ss=data[k];p0=z['p0'];n=len(p0);ii=np.arange(n);t=k+'_';actual={};evaluation={}
    for a in METH:
     nm=k+'/'+a;m=self.learn[k,a];cp,kp=families[nm];bu=nm+'/'+pt;credit=self.credit[bu];previous=credit;rows=[];vals=[];ds=[];earlyz=[];nextq=[];fct=plans[nm];old=np.c_[p0,np.maximum(0,ss['base'][ii,p0])];ref=np.c_[np.zeros(n,int),np.maximum(ss['nom'][:,0],0)];oldnat=np.c_[z['u'],np.maximum(ss['inc'][ii,z['u']],0)];vv={'old':old,'base':ref,'incoming':oldnat,'current':cp['whole'],'kept':kp['whole'],'fixed':cp['fixed'],'earlyonly':cp['earlyonly'],'freq':cp['freq'],'utility':cp['utility']}
     if ph=='blind':vv['selected']=vv[self.sel[nm]]
     for idx,card in enumerate(fct['plans']):
      h=card['h'];p=int(z['draw'][h]);a0=card['act'];full=(a0<0);ceiling=112 if both else (70 if full else 42)
      if pr and credit<ceiling:break
      todo={p0_:range(4) for p0_ in (0,1)} if both else {p:(range(4) if full else (int(ss['base'][h,p]),a0))}
      q=lab.buy(z,ss,h,todo);sz=q['bill'];assert sz<=ceiling
      if pr:credit-=sz
      rows.append(q);cost[nm+'/bought']+=1;cost[nm+'/bought_steps']+=sz;cost[nm+'/logical_routes']+=q['nr'];y=outcomes(q)
      if pt in ('discover','jury'):
       b=ss['base'][h,p];d=y[p]-y[p,b];ds.append(dict(x=ss['xx'][h,p][None],menu=ss['menu'][h,p][None],delta=d[None]))
       if pt=='discover':
        # Save all *actually tried* novel actions for the paired before/after learning diagnostic.
        for aa in np.flatnonzero((~ss['menu'][h,p])&np.isfinite(d)):
         nextq.append(dict(x=ss['xx'][h,p].copy(),base=int(b),menu=ss['menu'][h,p].copy(),root=q['root'],a=int(aa),delta=float(d[aa]),means=cp['means'][h,p,aa].tolist(),before=float(cp['pred'][h,p,aa]),request=int(cp['actions'][h,p])))
      elif pt=='early':earlyz.append(dict(x=z['px'][h:h+1],xx=ss['xx'][h:h+1],p0=p0[h:h+1],menu=ss['menu'][h:h+1],base=np.maximum(ss['base'][h:h+1],0),y=y[None]))
      elif pt in ('check','trial','blind'):
       actual_i={name:int(y[prx[h,0],prx[h,1]]) for name,prx in vv.items()};vals.append(actual_i)
     self.credit[bu]=credit;paid[nm]=dict(rows=rows,closing=credit);meas[nm]={name:sum(row[name] for row in vals) for name in vv} if vals else {}
     if ds:m.new['fit' if pt=='discover' else 'cal'].append(concat(ds))
     if nextq:self.probes[nm].extend(nextq)
     if earlyz:m.new['early'].append(concat(earlyz))
     if pt=='discover' and j%8==4:
      m.fit();m.calibrate();qq=self.probes[nm];diag[nm]=[]
      if qq:
       fc=m.predict(np.stack([q['x'] for q in qq]),np.array([q['base'] for q in qq]),np.stack([q['menu'] for q in qq]))
       for l,q in enumerate(qq):
        rr={kk:q[kk] for kk in ('root','a','delta','means','before','request')};aa=q['a'];rr.update(after=float(fc['pred'][l,aa]),after_means=fc['means'][l,aa].tolist(),after_request=int(fc['action'][l]));diag[nm].append(rr)
      self.probes[nm]=[]
     if pt=='jury':m.calibrate()
     if pt=='early':m.fit_early()
     if pt=='check' and vals:
      v=meas[nm];keep=max(('kept','old','current'),key=lambda l:v[l])
      if keep!='kept':self.keep[k,a]=Program() if keep=='old' else Program(m.state());self.gens[nm]=-1 if keep=='old' else j
      meas[nm]['take']=keep
     if ph=='trial':self.sel[nm]=max(('old','kept','current'),key=lambda l:meas[nm][l]) if vals else 'old'
     if not pr:evaluation[nm]=vv
    if not pr:
     roots=paid[k+'/'+METH[0]]['rows']
     for v in tasks[k]:
      h=v['h'];act=v['actual'];p,aa=map(int,evaluation[k+'/'+v['arm']]['current'][h]);q=roots[h];assert act['root']==q['root'] and act['p']==p and (act['a']==aa if ss['reach'][h,p] else act['a']==-1) and act['bits']==(q['bt'][p][aa] if ss['reach'][h,p] else q['ended'][str(p)])
   put(dd/'purchased.json',paid);put(dd/'first_attempts.json',tasks);put(dd/'feedback_revision.json',diag);cost.update(lab.cost);put(dd/'result.json',dict(part=pt,cost=cost,scored=meas,selection=self.sel if ph!='practice' else {},retained=dict(self.gens)))
  s.free(P);return pt,cost
