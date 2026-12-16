from learner398 import *
import os,time
def layout(z,b,C,rng):
 n=len(b);o=rng.permutation(n);cut=[int(n*t) for t in (.25,.61,.87)];ss,ww,tt,serv=np.split(o,cut);out=[]
 for sx,wx,tx in zip(*[np.array_split(i,C['tickets']) for i in [ss,ww,tt]]):
  opts=[]
  for h in sx:
   if not z['reach'][h]:continue
   for v in rng.permutation(np.flatnonzero(z['legal'][h]&(np.arange(4)!=b[h]))):
    def matches(ids):return ids[z['reach'][ids]&(z['g'][ids]==z['g'][h])&(b[ids]==b[h])&z['legal'][ids,v]]
    we=matches(wx);te=matches(tx)
    if not len(we) or not len(te):continue
    opts.append(dict(h=int(h),v=int(v),ws=we.tolist(),target=int(rng.choice(te))))
  if not opts:continue
  opts=[t for t in opts if len(t['ws'])>=2] or opts
  out.append(dict(opts=opts,scheduled=int(rng.integers(len(opts))),rnd=float(rng.random()),explore=float(rng.random())))
 return dict(s=ss.tolist(),w=ww.tolist(),t=tt.tolist(),serve=serv.tolist(),tickets=out)
def qname(r):
 return r['kind']+':'+str(r['cut'])
class Book:
 def __init__(self):self.r={}
 def add(self,g,t):self.r.setdefault(g,[]).append(t)
 def values(self,F,G,measured=True):
  # Same-condition corrections were actually tried as whole actions. Never delete negative experiments.
  co=np.zeros((len(F),9));cnt=np.zeros(len(F));ii=np.arange(len(F))
  for g in np.unique(G):
   ids=ii[G==g];records=self.r.get(int(g),[]);X=F[ids]
   if not records:continue
   credits={}
   for t in records:
    kind=t['rule']['kind'];cc=credits.setdefault(kind,[0.,0.]);cc[0]+=t['response'];cc[1]+=t['energy']
   for t in records:
    r=t['rule'];cr=credits[r['kind']];w=float(np.clip(cr[0]/(.1+cr[1]),0,1)) if measured else 1.;sim=1/(1+np.mean(abs(X-t['where']),axis=1));co[ids]+=sim[:,None]*w*output(r,X);cnt[ids]+=sim
  return co/np.maximum(1,cnt)[:,None]
class Study:
 def __init__(self,i,C,r):
  torch.set_num_threads(1);self.i=i;self.C=C;self.world=V.World(i,C,r);self.d=self.world.d;self.rules={};self.X={};self.P={};self.Q={};self.books={};self.stash={};self.ret={k:'natural' for k in K};self.selected={};self.saves={};self.nb=0;self.lib=V.js(V.LAST/'app1'/str(i)/'library.json');self.ip={k:V.init394(i,k)['augmented'] for k in K};self.th={k:V.Think(i,k,V.js(V.PRE/'fork2/start.json')['cfg']) for k in K};self.old={k:V.Route396(self.th[k],i,k,'ordinary') for k in K};src=OLD/'run1'/str(i);snap=load(src/'minute_10.pt');full=load(src/'continue_state.pt');meta={}
  for k in K:
   self.P[k]=Prior(snap,k,C);rows=warm_rows(i,k,C,full);self.X[k]=Archive(rows,self.P[k],C['seed']+i*211+int(k=='T'),C);self.Q[k]=Questions(i,k);self.books[k]={a:Book() for a in ARMS};meta[k]=dict(first=rows[0][-1],n=len(rows),unique=len(self.X[k].used),parent_snapshot_waves=j(src/'minute_10_retained.json')['waves'])
  put(self.d/'warm.json',meta);self.mark('initial',0)
 def snap(self,k,mode):
  return dict(model=freeze(self.X[k].model),books=copy.deepcopy(self.books[k][mode]) if mode in ARMS else Book(),mode=mode,mu=self.X[k].mu,sd=self.X[k].sd)
 def mark(self,lab,n):
  self.saves[lab]={k:self.snap(k,'usefulness') for k in K};torch.save(self.saves[lab],self.d/(lab+'.pt'));put(self.d/(lab+'_ids.json'),dict(waves=n,ret=self.ret))
 def durable(self):
  torch.save(dict(archive={k:dict(buf=a.buf,mu=a.mu,sd=a.sd,net=freeze(a.model),opt=a.opt.state_dict(),rng=a.rng.bit_generator.state) for k,a in self.X.items()},book=self.books,queries=self.Q,ret=self.ret,selected=self.selected,recipes=self.stash),self.d/'continue_state.pt')
 def stuff(self,k,z):
  b,rule=V.public_rule(z,self.lib[k],self.ip[k]);feat,p,fo=self.P[k].all(z['x'],b,z['g']);base=self.X[k].predict(feat,p);return dict(b=b,rule=rule,f=feat,p=p,fo=fo,base=base)
 def codes(self,k,z,st,mode,rec=None):
  b,Fo,P,base=[st[n] for n in ('b','f','p','base')];g=z['g'];I=np.arange(len(b));ll=Fo.shape[1];table=np.full((len(b),4,2),-np.inf);table[I,b,0]=0.;mode=rec['mode'] if rec else mode
  if mode=='natural':return 2*b
  if mode=='original':return 8+b
  if mode=='fixed_live':return 2*b+1
  if mode=='old_constant':
   hh=self.th[k].forecast(z,b);ea,_=self.old[k].choices(z,b,hh,V.phi(z,hh),'constant');return 2*ea+1
  if mode=='old_neural':return V.action(self.P[k].a.policy(st['fo'])[0],z,b)
  if rec is not None:base=self.X[k].predict(Fo,P,rec['model'])
  book=rec['books'] if rec else self.books[k].get(mode if mode!='unverified' else 'usefulness')
  # Own-late forecast of the same physical program could vary with the nominated early alternative.
  # Average those forecasts across legal alternatives so this program is not counted several times by taking a max.
  lt=np.zeros(len(b));nc=np.zeros(len(b));fallback=st['fo']['proper'][I,b,1]
  for v in range(4):
   pred=base[:,v].copy();grp=b*16+4*v+g
   if book is not None and mode!='ordinary':pred+=book.values(Fo[:,v],grp,mode!='unverified')
   en=(b!=v)&z['legal'][:,v]&z['reach'];table[en,v,0]=pred[en,0];table[en,v,1]=pred[en,2];lt[en]+=pred[en,1];nc[en]+=1
  table[I,b,1]=np.where(nc>0,lt/np.maximum(nc,1),fallback);return V.action(table,z,b)
 def selectcodes(self,k,z,st,id0):
  return self.codes(k,z,st,id0) if id0 not in self.stash else self.codes(k,z,st,id0,self.stash[id0])
 def panel(self,ph,j0):
  C=self.C;pr=ph=='practice';stage='learn' if pr and j0%C['cycle']!=C['cycle']-1 else 'audition' if pr else ph
  n=C['pool'] if stage=='learn' else C['hold'] if ph=='blind' else C['challenge'];Z,_,d,up,co=self.world.panel(ph,j0,n);cc=Counter({'up/'+n:int(v) for n,v in up.items()});cc.update(co);fits={}
  if stage=='learn' and j0 and j0%C['cycle']==0:
   for k in K:fits[k]=self.X[k].fit(C['train_steps'])
   put(d/'ordinary_consolidation.json',fits)
  S={k:self.stuff(k,z) for k,z in Z.items()};plans={};serve={};split={};charges={};rngs={}
  for k,z in Z.items():
   st=S[k];b=st['b'];rngs[k]=np.random.default_rng(C['lottery']+3559*self.i+199*j0+int(k=='T')*27+{'practice':0,'trial':333883,'blind':915103}[ph])
   if stage=='learn':
    split[k]=layout(z,b,C,rngs[k]);st['surv']=self.selectcodes(k,z,st,self.ret[k]);plans[k]=dict(ret=self.ret[k],held=split[k],service=st['surv']);charges[k]=[]
   else:
    ea={m:self.codes(k,z,st,m) for m in ('natural','original','fixed_live','old_constant','old_neural','ordinary','unverified',*ARMS)};ea['retained']=self.selectcodes(k,z,st,self.ret[k])
    if ph=='blind':
     ea['selected']=self.selectcodes(k,z,st,self.selected[k])
     for lab,s in self.saves.items():ea[lab]=self.codes(k,z,st,lab,s[k])
    st['ea']=ea;plans[k]=dict(ret=self.ret[k],commands=ea,selected=self.selected.get(k))
   V.npz(d/(k+'_public_model.npz'),x=st['f'],prior=st['p'],base=st['base'],b=b,g=z['g'],root=z['ids'],legal=z['legal'],reach=z['reach'])
  put(d/'preassigned.json',plans)
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as al,gzip.open(d/'references.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rf:
   E={k:V.Physical(self.world,k,z,S[k]['b'],S[k]['rule'],self.th[k],self.old[k],al,rf) for k,z in Z.items()}
   if stage=='learn':
    pick={};src={};asks={};obs={};rules={};nom={};answers={};unc={};ports={};tmp={};outcome={};service={}
    for k,z in Z.items():
     b=S[k]['b'];sp=split[k];f=E[k];hsel=f.fetch([(h,2*b[h]) for h in sp['s']]);defs={h:hsel[h,2*b[h]] for h in sp['s']};serv=f.fetch([(h,S[k]['surv'][h]) for h in sp['serve']]);service[k]=dict(ordinary=defs,service=[dict(h=h,res=serv[h,S[k]['surv'][h]],B=f.reference(h)) for h in sp['serve']]);ss=[]
     for t,tk in enumerate(sp['tickets']):
      opts=tk['opts'];bad=[p for p in opts if not (defs[p['h']]['bit']&z['g'][p['h']])];sched=opts[tk['scheduled']];fail=bool(len(bad)) and (j0+t)%4!=0
      if fail:
       h0,v0,wx=V.src_choice([(p['h'],p['v'],p['ws']) for p in bad],{h:v['bit'] for h,v in defs.items()},S[k]['fo']);p=next(t for t in bad if t['h']==h0 and t['v']==v0)
      else:p=sched
      ss.append(dict(**p,b=int(b[p['h']]),why='failure' if fail else 'routine',ordinal=t))
     pick[k]=ss
    put(d/'ordinary.json',service);put(d/'source_and_reserved_recipient.json',pick);V.write(al,['phase','sources'])
    for k,z in Z.items():
     st=S[k];b,Fo,base=st['b'],st['f'],st['base'];ss=pick[k];paid=E[k].cases([(p['h'],p['v']) for p in ss]);src[k]=[paid[p['h'],p['v']] for p in ss];q=st['fo'];tab=self.P[k].a.policy(q)[0];Q=self.Q[k];ad=[]
     for p,c,tk in zip(ss,src[k],split[k]['tickets']):
      h,v,ws=p['h'],p['v'],p['ws'];x,old= qfeat(self.P[k],q,tab,h,v,ws,c);ridx=min(int(tk['rnd']*len(ws)),len(ws)-1);qm={name:Q.scores(name,x) for name in ARMS[:2]};mode={name:(int(ridx) if tk['explore']<.25 or not np.ptp(val)>1e-12 else int(np.argmax(val))) for name,val in qm.items()};mode['random']=int(ridx);ad.append(dict(root=c['root'],pool=ws,old=ws[old],scores=qm,features=x,chosen={n:ws[u] for n,u in mode.items()},fit_sizes={r:len(Q.hist[r][1]) for r in ARMS[:2]}))
     asks[k]=ad
    put(d/'source_facts.json',src);put(d/'investigations_before_witness.json',asks);V.write(al,['phase','witnesses'])
    for k,z in Z.items():
     ss=pick[k];st=S[k];b,Fo,base=st['b'],st['f'],st['base'];paid=E[k].cases([(wh,p['v']) for p,ask in zip(ss,asks[k]) for wh in ask['chosen'].values()]);ow=[];rec=[];extra=[]
     for p,ask,s in zip(ss,asks[k],src[k]):
      h,v=p['h'],p['v'];g=groups(b[h],v,z['g'][h]);xs=Fo[h,v];ms=base[h,v];ys=raw(s);es=ys-ms;active={};wo={};rest={}
      for role,w in ask['chosen'].items():
       wh=paid[w,v];wo[role]=wh;xw=Fo[w,v];mw=base[w,v];yw=raw(wh);ew=yw-mw;a=self.X[k]
       rp=revise(a,g,xs,es,xw,ew);active[role]=rp
       if role=='usefulness':
        for nm,kind in [('source','source'),('pooled','pool'),('geometry','geometry')]:rest[nm]=revise(a,g,xs,es,xw,ew,kind)
        rest['swapped']=revise(a,g,xs,yw-ms,xw,ys-mw);rest['base']=recipe(g)
       # Source and witness result binding is kept; independent recipient has not entered the revision code.
      ow.append(wo);rec.append(active);extra.append(rest)
     obs[k],rules[k],unc[k]=ow,rec,extra
    put(d/'witness_facts.json',obs);put(d/'hypotheses_before_recipient.json',dict(main=rules,comparisons=unc));V.write(al,['phase','commit'])
    for k,z in Z.items():
     st=S[k];b,Fo,base=st['b'],st['f'],st['base'];preds=[];ccs=[]
     for p,wo,rs,zz,s,ask in zip(pick[k],obs[k],rules[k],unc[k],src[k],asks[k]):
      h,v,t=p['h'],p['v'],p['target'];f3=Fo[t,v];base3=base[t,v];rr={a:base3+output(rule,f3) for a,rule in {**rs,**zz}.items()};ys=raw(s);yw=raw(wo['usefulness']);w=ask['chosen']['usefulness'];rr['repeat_source']=ys;rr['repeat_witness']=yw;rr['nearest']=ys if np.sum((f3-Fo[h,v])**2)<np.sum((f3-Fo[w,v])**2) else yw
      rr['old_neural']=np.r_[V.get3(st['fo']['proper'],t,b[t],v),st['p'][t,v,3:]];rr['before_witness']=rr['source'];rr['keep']=np.zeros(9);preds.append(rr);ccs.append({a:code(b[t],v,best(u)) for a,u in rr.items()})
     ports[k],nom[k]=preds,ccs
    put(d/'third_predictions_and_issued_programs.json',dict(pred=ports,commands=nom));V.write(al,['phase','third'])
    for k,z in Z.items():
     req=[(p['target'],x) for p,row in zip(pick[k],nom[k]) for x in row.values()];paid=E[k].fetch(req);answers[k]=[{name:paid[p['target'],u] for name,u in plan.items()} for p,plan in zip(pick[k],nom[k])]
    put(d/'third_executions.json',answers);V.write(al,['phase','grade'])
    for k,z in Z.items():
     st=S[k];b,Fo,base=st['b'],st['f'],st['base'];Z0=E[k].cases([(p['target'],p['v']) for p in pick[k]]);all3=[];fb=[]
     for tno,(p,s,asked,observed,rs,third) in enumerate(zip(pick[k],src[k],asks[k],obs[k],rules[k],ports[k])):
      t,v=p['target'],p['v'];z0=Z0[t,v];all3.append(z0);y3=raw(z0);ys=raw(s);original=base[t,v];gain={};x=Fo[t,v];g=groups(b[t],v,z['g'][t]);assert z0['h']==t and t in split[k]['t']
      for role,w in asked['chosen'].items():
       assert w!=t and w in split[k]['w'] and p['h'] in split[k]['s'];yw=raw(observed[role]);obsx=np.r_[0.,yw[:3]];fals=int(obsx.max()>obsx[best(ys)]);before=third['source'];final=third[role];v0=nr(y3,before)-nr(y3,final);cr=output(rs[role],x);en=float(np.dot(WEIGHT,cr**2));resp=float(np.dot(WEIGHT*cr,y3-original));self.books[k][role].add(g,dict(rule=rs[role],where=x.copy(),response=resp,energy=en,roots=[s['root'],observed[role]['root'],z0['root']],wave=j0))
       fx=np.asarray(asked['features'])[asked['pool'].index(w)];self.Q[k].store(role,fx,v0 if role=='usefulness' else fals);gain[role]=dict(falsified=fals,benefit=v0,energy=en,agreement=resp);cc[k+'/'+role+'/tickets']+=1;cc[k+'/'+role+'/steps']+=s['steps']+observed[role]['steps']+z0['steps']
      self.X[k].add(z0['root'],g,x,st['p'][t,v],y3);fb.append(gain)
     self.Q[k].fit();outcome[k]=dict(actual=all3,feedback=fb)
    put(d/'third_measured_and_next_learning.json',outcome)
   else:
    captured={};judged={}
    for k,z in Z.items():
     st=S[k];ea=st['ea'];b=st['b'];needed=[(h,a0) for ac in ea.values() for h,a0 in enumerate(ac)]
     eps=E[k].fetch(needed);captured[k]=[{n:eps[h,ac[h]] for n,ac in ea.items()} for h in range(len(b))]
    put(d/'whole_issued_executions.json',captured);V.write(al,['phase','whole_grade'])
    for k,z in Z.items():
     st=S[k];b=st['b'];ea=st['ea'];needed=[(h,2*v+s) for h in range(len(b)) for v in (np.flatnonzero(z['legal'][h]) if z['reach'][h] else [b[h]]) for s in (0,1)] if ph in ('trial','blind') else [];check=E[k].fetch(needed);forms=[];tot=Counter()
     for h,t in enumerate(captured[k]):
      B=E[k].reference(h);sy={n:V.uof(B['bit'],v['bit'],int(z['g'][h])) for n,v in t.items()};tot.update(sy);forms.append(dict(root=int(z['ids'][h]),B=B,score=sy,legit={a:v for (e,a),v in check.items() if e==h}))
     before=self.ret[k];winner=None;key=None
     if ph!='blind':
      menu=['retained','natural','old_constant','old_neural','original','fixed_live','ordinary',*ARMS,'unverified'];winner=max(menu,key=tot.get);key=before if winner=='retained' else winner
      if winner in (*ARMS,'unverified','ordinary'):
       key=f'{k}_{winner}_{ph}_{j0}';fn='usefulness' if winner=='unverified' else winner;ss=self.snap(k,fn);ss['mode']=winner;self.stash[key]=ss
      if ph=='trial':self.selected[k]=key
      else:self.ret[k]=key
     judged[k]=dict(rows=forms,tot=tot,before=before,option=winner,after=key)
    put(d/'whole_grade.json',judged)
   for k,f in E.items():
    assert all(e is None for e in f.ss.values());cc.update(episodes=len(f.ends)+f.nn.n,steps=f.steps+f.nn.steps,acting=len(f.ends),reference=f.nn.n)
  put(d/'cost.json',dict(stage=stage,counts=cc));return stage,dict(cc)

