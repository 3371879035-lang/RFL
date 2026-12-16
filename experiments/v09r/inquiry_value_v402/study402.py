from native402 import *
from learner402 import Learning
ROLES=('learned','random','information','myopic','late_only','confirm_only','unread','first_only')
def slot_list(seq):return list(dict.fromkeys(int(s) for s in seq))
class Study:
 def __init__(self,i,C,r):
  self.i=i;self.C=C;self.W,self.lib,self.ip,self.early,self.late=sameC((C,r),i,None);self.d=self.W.d;self.L={k:Learning(i,k,C) for k in 'UT'};self.doses={};self.elect={k:Counter() for k in 'UT'};self.final={};self.mark('initial',0)
 def mark(self,tag,w):
  self.doses[tag]={k:l.start for k,l in self.L.items()}
  with (self.d/(tag+'.pkl')).open('xb') as f:pickle.dump({k:l.snap() for k,l in self.L.items()},f,protocol=5)
  put(self.d/(tag+'.json'),dict(wave=w,stats={k:[v.steps,v.newest,len(v.treeF)-v.arch_count,v.start.name,v.reviewed,v.adopted] for k,v in self.L.items()}))
 def freeze(self):
  for k,z in self.elect.items():self.final[k]=max(('learned','random','information','myopic','confirm_only','never'),key=lambda n:z[n])
  put(self.d/'before_blind.json',dict(chosen=self.final,trial=self.elect))
  with (self.d/'continue.pkl').open('xb') as f:pickle.dump(self.L,f,protocol=5)
 def diagnose(self,E,L,h,z,initial,pre,base,rng,practice,w,k,fr):
  a=E.start(h);m=[initial,*base];idx=canon(m);x=observed(pre,m,z,a['g']);B=L.reading(x,idx);rnd=int(rng.integers(len(B.a)));f,info,my=B.features();scores=L.Q.predict(B);roleq={n:L.Q.issue(B,n,rnd) for n in ROLES};qs={n:B.pairs[i].tolist() for n,i in roleq.items()};E.stage='issue_questions';E.log('issue',h,z['sid'],codes(m),idx,qs,B.m,B.C,B.R,scores,info,my,idx.tolist(),L.start.name);E.stage='first_trial'
  one,ref=E.slate(h,0,m,slot_list(v for p in qs.values() for v in p));noms={};pstate={}
  for n,i in roleq.items():
   aa,bb=qs[n];dy=one[aa][0]-one[bb][0];p,mu,cv=B.first(i,dy,n not in ('unread','confirm_only'));noms[n]=p;pstate[n]=[mu,cv,dy];E.log('nominate',h,n,aa,bb,ref,one[aa][1],one[bb][1],dy,p,float(mu[p]-mu[0]))
  E.stage='whole_confirmation';one1,ref1=E.slate(h,1,m,slot_list([0,*noms.values()]));kept={};forecast={};initial_guess={}
  for n,p in noms.items():
   mu,cv,_=pstate[n];dy=one1[p][0]-one1[0][0];keep,pred=B.second(p,mu,cv,dy,n not in ('unread','first_only'));kept[n]=keep;forecast[n]=pred;initial_guess[n]=int(p if mu[p]>mu[0] else 0);E.log('keep',h,n,p,ref1,one1[p][1],one1[0][1],dy,keep,pred)
  E.stage='sealed';E.log('lock',h,kept,noms);E.stage='future_measurement';held=[];sf=[]
  for t in range(2,3 if practice else 2+self.C['held']):
   YY,ids=E.paths(h,t,m);held.append(YY);sf.append(ids)
  E.stage='offline_complete_questions';y0,s0=E.paths(h,0,m);y1,s1=E.paths(h,1,m);Y=np.stack([y0,y1,held[0]]);audit_keep,audit_nom=B.all(y0,y1);rn=roleq['random'];assert kept['random']==audit_keep[rn] and noms['random']==audit_nom[rn];assert kept['learned']==audit_keep[roleq['learned']]
  target=None;probe=None
  if practice:
   target=L.add(x,idx,Y,B,fr);L.value(pre,Y.mean(0)[1:]);ev=[[] for _ in range(4)]
   for l,tr in enumerate(m):
    if tr[1]==0:ev[tr[0]].append(Y[:,l].mean())
   vv=np.array([np.mean(t) if t else np.nan for t in ev]);L.E.add(ph(a['x']),vv,1/max(1,np.isfinite(vv).sum()))
   E.stage='discover_condition';s=E.play(h,0,base[4]);e=base[4][0]
   if len(s['tr'])>5:
    t=int(rng.integers(5,len(s['tr'])));o=s['tr'][t];act=int(rng.choice([v for v in range(4) if v!=o[1]]));actual=E.play(h,0,(e,0),fixed=(t,act));X=feat(a['x'],e,t,o[0]+[o[1]],s['sub'][:t],[b[2] for b in s['tr'][:t]],s['tr'][4][0],E.old);refv=E.ref(h,0);diff=totalu(refv['bit'],actual['bit'],a['g'])-totalu(refv['bit'],s['bit'],a['g']);assert actual['tr'][:t]==s['tr'][:t];L.probe(X,act,diff);probe=[s['sid'],actual['sid'],refv['sid'],t,act,diff]
  return dict(h=h,root=a['rt'],goal=a['g'],actual=z['sid'],x=x,plans=codes(m),alias=idx,pairs=B.pairs,qs=roleq,prior=B.m,C=B.C,R=B.R,qvalue=scores,info=info,myopic=my,nom=noms,pre_keep=initial_guess,kept=kept,post=forecast,uniform_keepers=audit_keep,uniform_nominees=audit_nom,table=np.stack([y0,y1,*held]),receipts=[s0,s1,*sf],target=target,probe=probe)
 def panel(self,ph,w):
  c=self.C;practice=ph=='practice';Z,_,d,up,upc=self.W.panel(ph,w,c['pool']);ct=Counter();sumup=Counter(up);sumup.update(upc)
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,self.lib[k],self.ip[k]);E=Board(self.W,c,k,z,b,ph,w,self.early[k],self.late[k],f);L=self.L[k];rng=np.random.default_rng(c['seed']+223*self.i+3371*w+int(k=='T')+{'practice':0,'trial':172001,'blind':351011}[ph]);order=rng.permutation(np.flatnonzero(z['reach']));N=c['tasks'] if practice else c['eval_tasks'];hs=order[:N];reviews=order[N:N+c['review']];ordhs=order[N+c['review']:N+c['review']+c['ordinary']];whole=[];ordinary=[];trialcases=[];sessions=[];ad=None;fr=np.zeros_like(L.fr)
    if practice:
     if w%c['tree_period']==0 and w>0:L.newrule()
     if w%c['block']==0:
      candidate=L.arbiter();candidate.name='wave_'+str(w);L.block=dict(cand=candidate,inc=L.start,diff=0,n=0)
     E.stage='independent_default_review'
     for h in reviews:
      h=int(h);a=E.start(h);op=cold(E,L,h,L.block['inc']);np0=cold(E,L,h,L.block['cand']);E.log('issue_review',h,pid(op),pid(np0),L.block['inc'].name,L.block['cand'].name);ref=E.ref(h,-1);v0=E.play(h,-1,op);v1=E.play(h,-1,np0);dv=totalu(ref['bit'],v1['bit'],a['g'])-totalu(ref['bit'],v0['bit'],a['g']);L.block['diff']+=dv;L.block['n']+=1;whole.append([h,ref['sid'],v0['sid'],v1['sid'],dv])
     E.stage='ordinary_practice'
     for h in ordhs:
      h=int(h);a=E.start(h);pre,base=generate(a,L);can=canon(base);ix=np.flatnonzero(can==np.arange(6));p=int(rng.choice(ix));v=E.play(h,-1,base[p]);rr=E.ref(h,-1);u=totalu(rr['bit'],v['bit'],a['g']);yy=np.full(6,np.nan);yy[can==p]=u;L.value(pre,yy,ordinary=True);ordinary.append([h,p,codes(base),rr['sid'],v['sid'],u])
    st=L.start;osh=L.ordinary_start() if not practice else None;pending=L.arbiter() if not practice else None
    for h in hs:
     h=int(h);a=E.start(h);pre,base=generate(a,L);p0=cold(E,L,h,st);E.stage='ordinary_experience';E.log('first_plan',h,pid(p0),st.name);zz=E.play(h,-1,p0);fail=not bool(zz['bit']&a['g']);E.log('observed',h,zz['sid'],a['g'],fail);diag=self.diagnose(E,L,h,zz,p0,pre,base,rng,practice,w,k,fr) if fail else None
     normal_u=None;normal_ref=None
     if practice:
      E.stage='ordinary_outcome_learning';nr=E.ref(h,-1);normal_ref=nr['sid'];normal_u=totalu(nr['bit'],zz['bit'],a['g']);px,mm=(pre,base) if pid(p0) in [pid(v) for v in base] else st.gen.menu(a['x'],a['b'],a['e'],a['legal']);yy=np.array([float(normal_u) if pid(v)==pid(p0) else np.nan for v in mm]);assert np.isfinite(yy).any();L.value(px,yy,ordinary=True)
     if diag is not None:
      trialcases.append(diag)
      if ph=='trial':
       y=diag['table'][2:].mean(0)
       for nm,p in diag['kept'].items():self.elect[k][nm]+=float(y[p]-y[0])
       self.elect[k]['never']+=0.
     if not practice:
      E.stage='external_default_comparison';ref=E.ref(h,-1);programs=dict(retained=p0,predecessor=base[3],public=base[0],ordinary_only=cold(E,L,h,osh),pending=cold(E,L,h,pending))
      if ph=='blind':programs.update({'dose_'+nm:cold(E,L,h,o[k]) for nm,o in self.doses.items()})
      compare={}
      for nm,op in programs.items():
       vv=E.play(h,-1,op);compare[nm]=[vv['sid'],totalu(ref['bit'],vv['bit'],a['g']),pid(op)]
     else:ref=None;compare={}
     sessions.append(dict(h=h,rt=a['rt'],g=a['g'],scheme=pid(p0),sid=zz['sid'],experienced_bit=zz['bit'],failure=fail,ref=ref['sid'] if ref else normal_ref,normal_u=normal_u,compare=compare))
    if practice:
     L.fr+=fr;L.train(c['updates'])
     if (w+1)%c['block']==0:
      bb=L.block;win=bb['diff']>0
      if win:L.start=bb['cand']
      L.adopted+=int(win);L.reviewed+=1;ad=dict(candidate=bb['cand'].name,before=bb['inc'].name,diff=bb['diff'],n=bb['n'],adopted=win,after=L.start.name)
    put(d/(k+'_record.json'),dict(normal=sessions,reviews=whole,ordinary=ordinary,failures=trialcases,adoption=ad,tree=L.gen.rule.id,rootmass=fr.sum(),chosen_before_blind=self.final.get(k),cost=E.ct));ct.update(E.ct)
  put(d/'cost.json',dict(native=ct,upstream=sumup));return ct
