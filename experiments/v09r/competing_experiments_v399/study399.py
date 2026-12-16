from model399 import *
import sys,gzip,copy,time
BASE=P.parent/'revisable_explanations_v398';sys.path.insert(0,str(BASE))
from program398 import V,OLD,FeedbackPolicy,Branch,openat,pbest,K
from second397v2 import Session
from policy398 import FeedbackProgram
from prepare399 import signature,classes
def put(f,p):write(f,p)
def phase(fl,k,name):V.write(fl,['phase',k,name])
class Rig(Branch):
 def end(self,req):
  req=sorted(set(tuple(map(int,s)) for s in req));self.open([(h,e) for h,e,a in req]);out={}
  if not hasattr(self,'tap'):self.tap={}
  for h,e,a in req:
   p=self.p[h,e];real=-3 if p['nat']<0 else p['nat'] if a==4 else a;key=(h,e,real)
   if key not in self.cache:
    s=self.ss[h,e];s=s if s is not None else Session(self.W,self.z,h,e);self.ss[h,e]=None;assert s.o5==p['o5'];v,body=s.finish(len(self.cache)+1,self.k,real,self.log);self.cache[key]=v;self.tap[v['id']]=signature(body);self.steps+=v['steps']
   out[h,e,a]=self.cache[key]
  return out
 def run(self,sel):
  res=self.end([(h,self.b[h],a) for h,ac in sel.items() for a in ac]);return {h:{int(a):res[h,self.b[h],a] for a in ac} for h,ac in sel.items()}
 def event(self,p,c,asked):
  did,nx=self.tap[p['id']];bc=self.tap[c['id']];return int((p['bit']^c['bit'])+4*(did==asked)+8*(nx!=bc[1]))
 def row(self,h,x,n,b,items):
  ac=[items[a] for a in range(4)];sig=[self.tap[o['id']] for o in ac];return (int(self.z['ids'][h]),x,n,b,[o['bit'] for o in ac],[s[0] for s in sig],classes([s[1] for s in sig]))
def layout(d,nats,g,cap,rng):
 o=rng.permutation(len(nats));s,w,rest=np.split(o,[int(len(o)*.38),int(len(o)*.76)]);ts=[]
 for A,B in zip(np.array_split(s,cap),np.array_split(w,cap)):
  op=[]
  for h in A:
   if nats[h]<0:continue
   tr=B[(nats[B]==nats[h])&(g[B]==g[h])]
   if len(tr):op.append([int(h),int(rng.choice(tr))])
  if op:ts.append(dict(options=op,scheduled=int(rng.integers(len(op))),coin=rng.random(4)))
 return dict(s=s,t=w,rest=rest,tickets=ts)
def point(B,m,n,g,b,c,xs,xt,ws,wt,baseL,addL,info,lg,cg):
 sw=norm(ws*baseL*addL);sl=B.delta(n,g,(b,c));ps=marginal(sl,sw);D=B.delta(n,g);p=marginal(D,wt);linked=marginal(D,norm(wt*baseL*addL))
 if m=='ind':linked=p
 fx=smooth_feature(B,xs,xt,info,p,linked,sw);lam=0. if m=='ind' else float(np.clip(lg.value(fx),0,1));t=p+lam*(linked-p);alt,act,ft,vals=winner(t,n);adj=cg.value(ft);r=dict(S=ps,T=t,P=p,link=linked,lam=lam,open=act,alternate=alt,pred=float(vals[alt]),adjust=adj,adjusted=alt if vals[alt]+adj>0 else n,hardlink=pick(linked@np.arange(-2,3),n),fx=fx,ft=ft)
 return r
WIRE=['none','active','random','contrast','terminal','misbound','ind','both','follow']
MENU=['natural','old398','old_neural','cal_ind','ind','cal_none','none','cal_active','active','cal_random','random','contrast','terminal','cal_follow','follow','cal_both','both']
class Study:
 def __init__(self,i,C,r):
  torch.set_num_threads(1);self.i=i;self.C=C;self.world=V.World(i,C,r);self.d=self.world.d;self.lib=V.js(V.LAST/'app1'/str(i)/'library.json');self.ip={k:V.init394(i,k)['augmented'] for k in K};self.th={k:V.Think(i,k,V.js(V.PRE/'fork2/start.json')['cfg']) for k in K};self.old={k:V.Route396(self.th[k],i,k,'ordinary') for k in K};self.h={k:FeedbackPolicy(OLD/'second2'/str(i),k).later for k in K};self.ret={k:FeedbackProgram(BASE/'program1/portable'/str(i)/k) for k in K};self.mem={k:Bank(i,k,C) for k in K};self.lg={k:Ridge('link') for k in K};self.cg={k:Ridge('calibration') for k in K};self.select={};self.trial={k:Counter() for k in K};self.ticks=[];self.lite={};self.mark('initial',0)
 def mark(self,tag,n):
  save={k:dict(bank=self.mem[k].capture(),link=self.lg[k],cal=self.cg[k]) for k in K};torch.save(save,self.d/(tag+'.pt'));put(self.d/(tag+'.json'),dict(waves=n,rows={k:len(self.mem[k].rows) for k in K},active={k:len(self.mem[k].rt) for k in K}));self.lite[tag]={k:self.frozen(k) for k in K}
 def frozen(self,k):
  a=self.mem[k];z=object.__new__(Bank)
  for name in ['rt','x0','sd','z','B','ev','embedding','rho','channel','inv']:setattr(z,name,getattr(a,name))
  z.net=copy.deepcopy(a.net).eval();return z
 def choose(self):
  self.select={k:max(MENU,key=lambda m:self.trial[k][m]) for k in K};put(self.d/'selection_before_blind.json',dict(available=MENU,utility=self.trial,selected=self.select))
 def panel(self,ph,j):
  C=self.C;learn=ph=='practice';count=C['pool'] if learn else C['trial_pool'] if ph=='trial' else C['blind_pool'];Z,_,d,up,co=self.world.panel(ph,j,count);cost=Counter({'up/'+k:int(v) for k,v in up.items()});cost.update(co);res={}
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fl,gzip.open(d/'references.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rf:
   for k in K:
    rng=np.random.default_rng(C['seed']+self.i*3919+j*127+73*(k=='T')+{'practice':0,'trial':15337,'blind':49997}[ph]);B=self.mem[k];z=Z[k];b,old=V.public_rule(z,self.lib[k],self.ip[k]);f=Rig(self.world,k,z,b,old,self.th[k],self.old[k],fl,rf);lg,cg=self.lg[k],self.cg[k]
    if learn and j and j%C['period']==0:put(d/(k+'_consolidate.json'),B.fit(C['updates']))
    phase(fl,k,'prefix');dr=openat(f,self.h[k],z,b,range(len(b)));xs=np.stack([dr[h]['x'] for h in range(len(b))]);nat=np.array([f.p[h,int(b[h])]['nat'] for h in range(len(b))]);g=z['g'];root=z['ids'];V.npz(d/(k+'_receipt.npz'),x=xs,b=b,nat=nat,g=g,root=root);sl=layout(d,nat,g,C['pairs'] if learn else max(C['pairs'],int(count/8)),rng);put(d/(k+'_slate.json'),sl)
    phase(fl,k,'ordinary_source');S=f.run({int(h):[4] for h in sl['s']});sels=[]
    for j0,tk in enumerate(sl['tickets']):
     opt=tk['options'];fail=[p for p in opt if not S[p[0]][4]['bit']&int(g[p[0]])];trig=bool(fail) and (j+j0)%4!=0;h,t=fail[int(tk['coin'][2]*len(fail))] if trig else opt[tk['scheduled']]
     sels.append(dict(h=h,t=t,why='failure' if trig else 'scheduled',coin=tk['coin'],B=f.B(h),C=S[h][4]))
    put(d/(k+'_source_facts.json'),dict(s=S,chosen=sels));tasks=[];cards=[]
    for v in sels:
     h,t=v['h'],v['t'];n=int(nat[h]);gg=int(g[h]);bb=v['B']['bit'];c=v['C']['bit'];w=B.weight(xs[h]);bc=B.baseL(n,bb,c);post=norm(w*bc);r,q,rq,dq,ms=design(B,post,n,gg,bb,c,v['coin'],v['why']=='scheduled');other=next(a for a in range(4) if a not in (r,n,q));task=dict(h=h,t=t,n=n,g=gg,b=bb,c=c,ws=w,wt=B.weight(xs[t]),bc=bc,r=r,q=q,rq=rq,dq=dq,other=other,menu=ms);tasks.append(task)
     cards.append(dict(h=h,r=r,q=q,rq=rq,dq=dq,other=other,choices=ms))
    put(d/(k+'_competing_before_test.json'),cards);phase(fl,k,'chosen_probe')
    first=f.run({o['h']:set([o['q'],o['rq'],o['dq']]) for o in tasks});single=[];followup=[];answer1=[]
    for o in tasks:
     h,t,n,gg,bb,c,ws,wt,bl,r,q,other=[o[v] for v in ['h','t','n','g','b','c','ws','wt','bc','r','q','other']];read={a:f.event(m,S[h][4],a) for a,m in first[h].items()};e=read[q];like=B.obsL(n,q,e);post=norm(ws*bl*like);slv=B.delta(n,gg,(bb,c))[:,r];pe=np.bincount(B.ev[n,:,other],weights=post,minlength=16)@B.channel;pay=np.bincount(B.ev[n,:,other],weights=post*slv,minlength=16)@B.channel;v2=float(np.maximum(0,pay).sum()-max(0,post@slv));card=next(z0 for z0 in o['menu'] if z0['q']==q);rejected=bool(card['rivals']) and all(z0['p'][e]==0 for z0 in card['rivals']);follow=bool(v2>1e-10 or rejected)
     def call(m,L):
      inf=float(-np.log(max(1e-12,float(norm(ws*bl)@L))));return point(B,m,n,gg,bb,c,xs[h],xs[t],ws,wt,bl,L,inf,lg,cg)
     ss={m:call(m,B.obsL(n,q0,read[q0])) for m,q0 in [('active',q),('random',o['rq']),('contrast',o['dq'])]}
     for m,ll in [('terminal',B.obsL(n,q,e,True)),('misbound',B.obsL(n,other,e)),('none',1.+ws*0),('ind',1.+ws*0)]:ss[m]=call(m,ll)
     o.update(e=e,follow=follow);single.append(ss);answer1.append(dict(measured=first[h],events=read));followup.append(dict(other=other,ask=follow,unexplained_by_pair=rejected,remaining_voi=v2,mean_without=float(np.dot(post,slv)),possible_after=pay/pe))
    put(d/(k+'_first_answers.json'),answer1);put(d/(k+'_one_probe_predictions.json'),single);put(d/(k+'_followup_before_second_test.json'),followup);phase(fl,k,'second_probe');both=f.run({o['h']:[o['other']] for o in tasks});ss_all=[];noms=[]
    for ix,(o,ss) in enumerate(zip(tasks,single)):
     h,t,n,gg,bb,c,ws,wt,bl,r,q,other=[o[v] for v in ['h','t','n','g','b','c','ws','wt','bc','r','q','other']];o2=f.event(both[h][other],S[h][4],other);l=B.obsL(n,q,o['e'])*B.obsL(n,other,o2);tw=point(B,'both',n,gg,bb,c,xs[h],xs[t],ws,wt,bl,l,float(-np.log(max(1e-12,float(norm(ws*bl)@l)))),lg,cg);ss['both']=tw;ss['follow']=tw if o['follow'] else ss['active'];pa=dr[t]['p'];nb=pbest(pa['value']);pn=n if nb==5 else int(nb);or0=f.p[t,int(b[t])]['resp'];oo=self.ret[k].late(b[t],gg,xs[t],or0,pn);old398=n if oo==4 else int(oo)
     target={m:pr['open'] for m,pr in ss.items()};source={m:r if pr['S'][r]@np.arange(-2.,3)>0 else n for m,pr in ss.items()};target.update({'cal_'+m:pr['adjusted'] for m,pr in ss.items()});target.update({'reserve_'+m:r if pr['T'][r]@np.arange(-2.,3)>0 else n for m,pr in ss.items()});target.update(natural=n,old398=old398,old_neural=pn,copy_source=source['active'],full_link=ss['active']['hardlink'])
     if ph=='blind':
      target['selected']=target[self.select[k]]
      for tag,v in self.lite.items():
       z0=v[k];pv=marginal(z0.delta(n,gg),z0.weight(xs[t]));target[tag+'_ordinary']=pick(pv@np.arange(-2.,3),n)
     noms.append(dict(h=h,t=t,source=source,target=target,second_fact=both[h][other],second_event=o2))
    put(d/(k+'_two_or_follow_predictions.json'),[{m:z0[m] for m in ['both','follow']} for z0 in single]);put(d/(k+'_complete_nominations.json'),noms);phase(fl,k,'actual_nominated');hs=f.run({q['h']:set(q['source'].values()) for q in noms});ts=f.run({q['t']:set(q['target'].values()) for q in noms});put(d/(k+'_executed_before_grade.json'),dict(source=hs,target=ts));phase(fl,k,'full_practice')
    need=set(q['h'] for q in noms)|set(q['t'] for q in noms);routine=[int(h) for h in sl['rest'] if nat[h]>=0][:C['ordinary']];need.update(routine);full=f.run({h:range(4) for h in sorted(need)});default=f.run({h:[4] for h in range(len(b))});allb={h:f.B(h) for h in sorted(need)};updates=[];new={};sco=Counter()
    def credit(h):
     bb=allb[h]['bit'];c=default[h][4]['bit'];return np.array([int(utility(bb,np.array(full[h][a]['bit']),g[h])-utility(bb,np.array(c),g[h])) for a in range(4)])
    for o,ss,nom,ft in zip(tasks,single,noms,followup):
     h,t,r,q=o['h'],o['t'],o['r'],o['q'];dy=credit(t);sy=credit(h);z0=ss['active'];y=np.eye(5)[dy+2];D=z0['link']-z0['P'];ew=float(np.sum(D*D));alignment=float(np.sum(D*(y-z0['P'])));alt=z0['alternate'];cy=float(dy[alt]-z0['pred']);updates.append(dict(h=h,t=t,actual_source=sy,actual_target=dy,weight=ew,alignment=alignment,selected_residual=cy))
     if learn:lg.learn(z0['fx'],ew,alignment);cg.learn(z0['ft'],1,cy)
     for m,a0 in nom['target'].items():sco[m]+=int(dy[a0])
     for role,qq in [('active',[q]),('random',[o['rq']]),('contrast',[o['dq']]),('both',[q,o['other']]),('follow',[q,o['other']] if ft['ask'] else [q])]:
      cost[k+'/'+role+'/probes']+=len(qq);cost[k+'/'+role+'/probe_steps']+=sum(full[h][a0]['steps'] for a0 in qq)
    if learn:
     for h in sorted(need):new[h]=B.add(*f.row(h,xs[h],int(nat[h]),allb[h]['bit'],full[h]))
     for h in range(len(b)):
      if nat[h]>=0:B.single(int(root[h]),xs[h],int(nat[h]),default[h][4]['bit'])
     lg.fit();cg.fit()
    elif ph=='trial':self.trial[k].update(sco)
    put(d/(k+'_raw_grade_and_next_learning.json'),dict(full=full,default=default,ref=allb,ordinary=routine,labels=updates,novel=new,scores=sco,source_count=len(tasks)));assert all(v is None for v in f.ss.values());cost.update(episodes=len(f.cache)+f.ref.n,steps=f.steps+f.ref.steps,acting=len(f.cache),reference=f.ref.n);res[k]=dict(n=len(tasks),scores=sco)
  put(d/'cost.json',dict(phase=ph,counts=cost));return dict(cost=cost,mechanism=res)

