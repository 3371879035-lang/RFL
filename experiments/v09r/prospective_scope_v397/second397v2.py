from questions397b2 import *
import argparse,time
SELECTORS=('ground','public','swapped','random')
class Branch:
 def __init__(self,W,k,z,b,rules,th,old,log,rf):
  self.W,self.k,self.z,self.b,self.rule,self.th,self.old=W,k,z,b,rules,th,old;self.log=log;self.ref=Native(W,rf);self.refs={};self.p={};self.ss={};self.cache={};self.steps=0
 def B(self,h):
  if h not in self.refs:self.refs[h]=self.ref.run(self.k,self.z,h,'reference','reference')[0]
  return self.refs[h]
 def open(self,req):
  req=sorted(set((int(h),int(u)) for h,u in req)-set(self.p));rr=[];ls=[]
  for h,e in req:
   assert self.z['legal'][h,e];s=Session(self.W,self.z,h,e);self.ss[h,e]=s;v=dict(root=int(self.z['ids'][h]),o4=s.o4,o5=s.o5,did=s.did[4] if s.o4 else None,nat=s.o5[9] if s.o5 else -3,resp=-3,old=-3);self.p[h,e]=v;cur=self.th.current(self.z,h,e,s)
   if cur is not None:rr.append(cur);ls.append((h,e))
  if rr:
   qt=self.th.actual(rr);v=np.einsum('nam,am->na',qt['v'],self.old.w)
   for t,(h,e) in enumerate(ls):
    p=self.p[h,e];a=int(v[t].argmax());p['resp']=a if v[t,a]>v[t,p['nat']] else p['nat'];p['old']=int(later(self.rule[h],zx(self.z['x'][h],p['o4'],p['o5'],e,p['did']),p['nat']))
  for h,e in req:write(self.log,['receipt',self.k,h,e,self.p[h,e]])
 def end(self,req):
  req=sorted(set(tuple(map(int,t)) for t in req));self.open([(h,e) for h,e,a in req]);out={}
  for h,e,a in req:
   p=self.p[h,e];real=-3 if p['nat']<0 else a if a<4 else p[{4:'resp',5:'nat',6:'old'}[a]];key=h,e,real
   if key not in self.cache:
    s=self.ss[h,e];s=s if s is not None else Session(self.W,self.z,h,e);self.ss[h,e]=None;assert s.o5==p['o5'];v,_=s.finish(len(self.cache)+1,self.k,real,self.log);self.cache[key]=v;self.steps+=v['steps']
   out[h,e,a]=self.cache[key]
  return out
 def predict(self,later,req):
  req=sorted(set(req));self.open(req);hv=np.array(req);hh=hv[:,0];uu=hv[:,1];q=later.predict(self.z['x'][hh],self.b[hh],uu,self.z['g'][hh],[self.p[h,e] for h,e in req]);return {tuple(a):{k:v[i] for k,v in q.items()} for i,a in enumerate(req)}
def tables(m,z,b):return prior_all(m,z,b)
def pbest(values):return max([5,0,1,2,3],key=lambda a:values[a])
def inputs(pre,h,b,e):
 a=np.asarray([x['value'][h,:] for x in pre]);p=pre[e]['p'][h];base=pre[b]['value'][h];return np.r_[e!=b,a[e,5]-base[5],max(a[e,:4].max(),a[e,5])-max(base[:4].max(),base[5]),p-pre[b]['p'][h],(e!=b)*one(e)].astype(float)
def early_score(model,z,b,pre,mode):
 base=np.zeros((len(b),4))
 for h in range(len(b)):
  for e in range(4):
   if mode=='naive':q=pre[e]['value'][h];base[h,e]=max(q[:4].max(),q[5])
   else:
    f=inputs(pre,h,b[h],e);w=model if mode=='earned' else model[:1];base[h,e]=f[:len(w)]@w
 base[~z['legal']]=-np.inf;a=base.argmax(1);I=np.arange(len(b));return np.where(base[I,b]>=base[I,a],b,a),base
def ff(z,h,b,v,live,pre,m):
 n=live['value'];return float(n[5])
def informative(p):return {a:[int(v['id']),int(v['bit']),int(v['steps'])] for a,v in p.items()}
def run(arg):
 i,C,r=arg;torch.set_num_threads(1);W=World(i,C,r);out=W.d;lib=js(LAST/'app1'/str(i)/'library.json');ip={k:init394(i,k)['augmented'] for k in K};th={k:Think(i,k,js(PRE/'fork2/start.json')['cfg']) for k in K};old={k:Route396(th[k],i,k,'ordinary') for k in K};Astate=torch.load(ROOT/'run1'/str(i)/('generation_'+str(C['A_generation'])+'.pt'),map_location='cpu',weights_only=False);A={k:Agent.restore(Astate[k+'/inquire'],None,C) for k in K};P={};late={};warm={};pool={};reg={k:([],[]) for k in K};coa={};meta={};total=Counter();chosen={}
 for k in K:
  db,nn0=archive(i,k,C);xx,yy,_=initial(i,k);seed=C['seed']+173*i+23*(k=='T');P[k]=Ordinary(xx,yy,dict(C,epochs=1,batch=48),seed);P[k].net.load_state_dict(Astate[k+'/passive']);late[k]=Later(db,seed);diag=late[k].train(C['start_updates']);warm[k]=copy.deepcopy(late[k]);warm[k].data={};meta[k]=dict(historical=nn0,initial=diag);pool[k]={nm:Pool() for nm in SELECTORS}
 put(out/'warm.json',meta)
 seq=[('investigate','practice',j) for j in range(C['windows'])]+[('calibrate','practice',j+C['windows']) for j in range(C['cal_windows'])]+[('trial','trial',0)]+[('blind','blind',h) for h in range(C['blind_panels'])]
 for stage,ph,j in seq:
  if stage in ('investigate','calibrate') and (j and j<C['windows'] and j%2==0 or j==C['windows']):
   diag={k:late[k].train(C['updates']) for k in K};put(out/f'refit_{j:03}.json',diag)
   if j==C['windows']:
    torch.save({k:dict(net=m.mod.state_dict(),mu=m.mu,sd=m.sd,ou=m.ou,os=m.os,pr=m.pr) for k,m in late.items()},out/'actual_late_policy_before_early_practice.pt')
  if stage=='trial':
   for k in K:
    x,y=map(np.asarray,reg[k]);coa[k]=dict(earned=fitted(x,y,np.zeros(x.shape[1])),glob=fitted(x[:,:1],y,np.zeros(1)))
   put(out/'earned_from_complete_programs.json',{k:{m:v.tolist() for m,v in t.items()} for k,t in coa.items()})
  cap=C['pool'] if stage=='investigate' else C['cal_pool'] if stage=='calibrate' else C['trial_pool'] if stage=='trial' else C['held_pool'];Z,_,d,up,sc=W.panel(ph,j,cap);cost=Counter({'up/'+s:int(v) for s,v in up.items()});cost.update(sc);outs={};sourceprog={};S={};ww={};intent={};PRED={};paid={};served={};truth={};held={};effects={};mat={};labels={};source_opts={};first={};aud={};calc={};trial={}
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log,gzip.open(d/'reference.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rf:
   for k,z in Z.items():
    b,rule=public_rule(z,lib[k],ip[k]);rng=np.random.default_rng(C['seed']+i*197+109*j+int(k=='T')*31+{'practice':0,'trial':55119,'blind':96677}[ph]);pre=tables(late[k],z,b);f=Branch(W,k,z,b,rule,th[k],old[k],log,rf);S[k]=dict(b=b,f=f,pre=pre,rng=rng);xx=X(z,b);q=A[k].forward(xx,b,z['g'],P[k].predict(xx));mat[k]=q;npz(d/(k+'_before.npz'),root=z['ids'],b=b,g=z['g'],pre=np.stack([v['value'] for v in pre],1),p0=np.stack([v['p'] for v in pre],1))
    if stage=='investigate':
     anchors,w,sv,tickets=design(z,b,dict(pairs=C['duels']),rng);source_opts[k]=dict(anchors=anchors.tolist(),pool=w.tolist(),tickets=tickets);ww[k]=w
   if stage=='investigate':
    put(d/'public_candidate_sets.json',source_opts)
    for k,z in Z.items():
     b,f,pre,rng=[S[k][t] for t in ('b','f','pre','rng')];op=source_opts[k];default=f.end([(h,b[h],5) for h in op['anchors']]);served[k]=[dict(h=h,v=int(b[h]),value=default[h,b[h],5]) for h in op['anchors']];c0={h:default[h,b[h],5]['bit'] for h in op['anchors']};ss=[]
     for t,tk in enumerate(op['tickets']):
      fail=[e for e in tk['opts'] if not (c0[e[0]]&z['g'][e[0]])];trig=bool(fail) and (j+t)%4!=0;h,v,ws=src_choice(fail,c0,mat[k]) if trig else tk['scheduled'];H=z['x'][ws]-z['x'][h];dist=np.mean((H/A[k].sd[:-4])**2,axis=1);w=ws[int(dist.argmin())];ss.append(dict(h=h,v=v,w=w,b=int(b[h]),why='failure' if trig else 'scheduled',root=int(z['ids'][h]),prospective_root=int(z['ids'][w]),ordinary=c0[h]))
     sourceprog[k]=ss
    put(d/'ordinary_sources.json',served);put(d/'first_experiments_and_common_witness_before_forks.json',sourceprog)
    for k,z in Z.items():
     b,f,pre,rng=[S[k][t] for t in ('b','f','pre','rng')];ss=sourceprog[k];fac=f.end([(t['h'],e,s) for t in ss for e in [t['b'],t['v']] for s in (5,4)]);po=f.predict(late[k],[(t['h'],e) for t in ss for e in (t['b'],t['v'])]) if ss else {};rr=[];aa=[];init=[]
     for t in ss:
      h,v,w,b0=[t[q] for q in ('h','v','w','b')];B=f.B(h);bb=B['bit'];p0={plan(e,s):fac[h,e,s] for e in (b0,v) for s in (5,4)};allc={};taken={};forecasts={}
      for e,o in [(b0,v),(v,b0)]:
       ob=f.p[h,e];taken[str(e)]=[ob['nat'],ob['resp']];c=fac[h,e,5]['bit'];other=fac[h,o,5]['bit'];qq=po[h,e];forecasts[str(e)]={name:a.tolist() for name,a in qq.items()}
       for a in range(4):
        if ob['nat']<0 or a in (ob['nat'],ob['resp']):continue
        allc[plan(e,a)]=dict(ground=float(qq['conditional'][a,c,bb]),public=float(qq['value'][a]),swapped=float(qq['conditional'][a,other,bb]))
      if allc:
       ids=list(allc);choose={s:max(ids,key=lambda tag:allc[tag][s]) for s in SELECTORS[:-1]};choose['random']=ids[int(rng.integers(len(ids)))]
      else:choose={}
      aa.append(dict(h=h,w=w,b=b0,v=v,previously_issued=taken,before=forecasts,menu=allc,proposed=choose));init.append(dict(h=h,B=B,first=p0))
     intent[k]=aa;first[k]=init
    put(d/'physically_observed_first_facts.json',first);put(d/'new_questions_before_untried_action.json',intent);write(log,['second_questions_issued'])
    for k,z in Z.items():
     b,f,pre=[S[k][t] for t in ('b','f','pre')];ss=sourceprog[k];rr=[];noms=[];ends=f.end([(t['h'],*unpl(tag)) for t in intent[k] for tag in t['proposed'].values()]);refq={}
     for i0,(t,p,fo) in enumerate(zip(ss,intent[k],first[k])):
      h,v,w,b0=[t[q] for q in ('h','v','w','b')];B=fo['B']['bit'];g=int(z['g'][h]);four=fo['first'];base=uof(B,four[plan(b0,5)]['bit'],g);probed={s:ends[h,*unpl(tag)] for s,tag in p['proposed'].items()};rr.append(probed);nm={}
      for s,tag in p['proposed'].items():
       options={**four,tag:probed[s]};score={};est={};srcabs={}
       for n,obs in options.items():
        e,a=unpl(n);sh=pre_score(pre,h,e,a)-pre_score(pre,h,b0,5);wh=pre_score(pre,w,e,a)-pre_score(pre,w,b0,5);fact=uof(B,obs['bit'],g)-base;raw=fact-sh;cn=four[plan(e,5)]['bit'];cs0=four[plan(b0,5)]['bit'];ps=float(pre[e]['p'][w,cn]);pb=float(pre[b0]['p'][w,cs0]);feat=pool[k][s].feat(z['x'][h],z['x'][w],ps,pb,sh,wh,fact,a,b0,e);rate=pool[k][s].rate(feat);pred=wh+rate*raw
        if n==plan(b0,5):pred=0.;wh=0.;raw=0.
        score[n]=pred;est[n]=dict(w0=wh,source_pred=sh,source_fact=fact,resid=raw,rate=rate,x=feat.tolist(),updated=pred);srcabs[n]=fact
       nm[s]=dict(question=tag,est=est,learned=max(score,key=score.get),no_source=max(est,key=lambda n:est[n]['w0']),repeat=max(srcabs,key=srcabs.get))
      noms.append(nm)
      # Enrich the frozen learner ONLY for the next fit, never for a question or nomination in this wave.
      for e in (b0,v):
       ob=f.p[h,e];vals={4:four[plan(e,4)]['bit']}
       for s,tag in p['proposed'].items():
        e0,a=unpl(tag)
        if e0==e:vals[a]=probed[s]['bit']
       physical_branch(late[k].data,z,b,h,e,ob['resp'],ob,B,four[plan(e,5)]['bit'],vals,t['why']=='scheduled')
     paid[k]=rr;labels[k]=noms
    put(d/'untried_source_results.json',paid);put(d/'all_nominations_before_witness_action.json',labels);write(log,['witness_nominations_issued'])
    for k,z in Z.items():
     b,f,pre=[S[k][t] for t in ('b','f','pre')];ss=sourceprog[k];req=[]
     for t,p in zip(ss,intent[k]):
      w=t['w'];req.extend((w,e,s) for e in (t['b'],t['v']) for s in (5,4));req.extend((w,*unpl(tag)) for tag in p['proposed'].values())
     vals=f.end(req);events=[]
     for t,p,nm in zip(ss,intent[k],labels[k]):
      h,v,w,b0=[t[q] for q in ('h','v','w','b')];ref=f.B(w);B=ref['bit'];g=z['g'][w];all0={plan(e,a):V for (j0,e,a),V in vals.items() if j0==w};cn=uof(B,all0[plan(b0,5)]['bit'],g);sy={n:uof(B,vv['bit'],g)-cn for n,vv in all0.items()};events.append(dict(h=h,w=w,B=ref,actual=all0,factual=sy))
      for s,zs in nm.items():
       for nm0,tt in zs['est'].items():
        if nm0!=plan(b0,5):pool[k][s].update(np.array(tt['x']),tt['resid'],tt['w0'],sy[nm0])
       cost[k+'/'+s+'/duels']+=1;cost[k+'/'+s+'/added_source_steps']+=paid[k][len(events)-1][s]['steps'];cost[k+'/'+s+'/added_witness_steps']+=all0[zs['question']]['steps']
      for e in (b0,v):
       ob=f.p[w,e];en={a:vv['bit'] for (w0,e0,a),vv in vals.items() if w0==w and e0==e};physical_branch(late[k].data,z,b,w,e,ob['resp'],ob,B,all0[plan(e,5)]['bit'],en,True)
     trial[k]=events
     for s in SELECTORS:pool[k][s].fit()
    put(d/'witness_outcomes_and_learning.json',dict(events=trial,transport={k:{s:a.co.tolist() for s,a in pp.items()} for k,pp in pool.items()}))
   else:
    for k,z in Z.items():
     b,f,pre,rng=[S[k][t] for t in ('b','f','pre','rng')];n=len(b);cc={};h0=[]
     if stage=='calibrate':
      for h in range(n):
       others=np.flatnonzero(z['legal'][h]&(np.arange(4)!=b[h]));h0.append(int(rng.choice(others)) if z['reach'][h] and len(others) else int(b[h]))
      ea={'own':b,'alternative':np.array(h0)}
     else:
      H=th[k].forecast(z,b);ea0=old[k].choices(z,b,H,phi(z,H),'constant')[0];q=mat[k];a16=action(A[k].policy(q)[0],z,b);a1,_=early_score(coa[k]['earned'],z,b,pre,'earned');g1,_=early_score(coa[k]['glob'],z,b,pre,'global');nv,_=early_score(None,z,b,pre,'naive');ea=dict(natural=b,legacy=b,prior_r=b,old_constant=ea0,scope16=a16//2,precommit=b,respond=b,warm_respond=b,empirical=g1,achieved=a1,unverified_max=nv)
     early={nm:u.tolist() for nm,u in ea.items()};put(d/(k+'_early_issued.json'),early);pref=set((h,int(e)) for u in ea.values() for h,e in enumerate(u))
     if stage in ('trial','blind'):pref.update((h,int(e)) for h in range(n) for e in (np.flatnonzero(z['legal'][h]) if z['reach'][h] else [b[h]]))
     post=f.predict(late[k],pref);wp=f.predict(warm[k],[(h,int(e)) for h,e in enumerate(b)]) if stage!='calibrate' else None
     for nm,es in ea.items():
      li=[]
      for h,e in enumerate(es):
       if nm=='natural':v=5
       elif nm in ('prior_r','old_constant'):v=4
       elif nm=='legacy':v=6
       elif nm=='scope16':v=4 if a16[h]%2 else 5
       elif nm=='precommit':v=pbest(pre[e]['value'][h])
       elif nm=='warm_respond':v=pbest(wp[h,e]['value'])
       else:v=pbest(post[h,e]['value'])
       li.append(v)
      cc[nm]=li
     if stage=='blind':
      cc['selected']=cc[chosen[k]];ea['selected']=ea[chosen[k]]
     portable={plan(h,e):dict(post=post[h,e]['value'].tolist(),p=post[h,e]['p'].tolist(),react=pbest(post[h,e]['value'])) for h,e in pref}
     put(d/(k+'_after_receipt_before_terminal.json'),dict(commands=cc,tables=portable))
     req=[(h,int(e),int(cc[nm][h])) for nm,es in ea.items() for h,e in enumerate(es)]
     if stage=='calibrate':req.extend((h,e,5) for h,e in pref)
     else:req.extend((h,e,a) for h,e in pref for a in range(6))
     ends=f.end(req);ar=[];sc0=Counter()
     for h in range(n):
      ref=f.B(h);B=ref['bit'];g=z['g'][h];raw={plan(e,a):v for (hh,e,a),v in ends.items() if hh==h};scores={s:uof(B,raw[plan(es[h],cc[s][h])]['bit'],g) for s,es in ea.items()};sc0.update(scores);ar.append(dict(root=int(z['ids'][h]),B=ref,branches=raw,values=scores))
      if stage=='calibrate' and b[h]!=h0[h]:
       e=h0[h];reg[k][0].append(inputs(pre,h,b[h],e));reg[k][1].append(scores['alternative']-scores['own'])
     if stage=='trial':chosen[k]=max(('natural','legacy','prior_r','old_constant','scope16','precommit','warm_respond','respond','empirical','achieved','unverified_max'),key=sc0.get)
     held[k]=dict(actual=ar,scores=dict(sc0),selected=chosen.get(k))
    put(d/'whole_programs.json',held)
    if stage=='trial':put(out/'choice_before_blind.json',chosen)
   for k,st in S.items():
    f=st['f'];assert all(v is None for v in f.ss.values());cost.update(episodes=len(f.cache)+f.ref.n,steps=f.steps+f.ref.steps,actual=len(f.cache),reference=f.ref.n)
  put(d/'cost.json',dict(stage=stage,counts=cost));total.update(cost)
 put(out/'end.json',dict(cost=total));return i
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;C=js(ROOT/'run1/start.json')['cfg'];C.update(js(ROOT/'second_contract_v2.json'));C.update(start_updates=138,updates=65);r=ROOT/('second_wire2' if w else 'second2');r.mkdir()
 if w:C.update(sources=[3],A_training=[0,8],old_late_training=[0,8],start_updates=15,updates=12,windows=3,cal_windows=1,pool=38,cal_pool=25,duels=3,trial_pool=25,held_pool=25,blind_panels=1,workers=1,starts=C['wire_starts'],phases={'practice':270,'trial':360,'blind':360})
 put(r/'start.json',dict(cfg=C,code={n:filehash(ROOT/n) for n in ('second_contract_v2.json','second397v2.py','questions397b2.py','scope397b.py','experiment397c.py')}));t=time.monotonic();ok=False
 try:
  with ProcessPoolExecutor(max_workers=C['workers']) as pool:
   for i in pool.map(run,[(i,C,r) for i in C['sources']]):print('source',i,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,elapsed=time.monotonic()-t))
if __name__=='__main__':main()
