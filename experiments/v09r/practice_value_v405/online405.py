from bridge405 import *
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import tempfile,time,hashlib,json,copy,gzip
ROLES=('feedback','terminal','ordinary','simple')
def vec3(xs):return np.asarray(xs,dtype=float)
def acts(values,c):return choose(u(values),c.unique)
class Line:
 def __init__(self,N):
  self.net=copy.deepcopy(N);self.live=N.pre.W.copy();self.memory=Experience();self.keepmem=Experience();self.rev=0;self.ad=0;self.tag='warm';self.challenge=None
 def before(self,c):
  m=self.keepmem.read(c);return self.net.prevalue(c,m,self.live),m
 def stage(self,w):
  self.challenge=(self.net.pre.W.copy(),copy.deepcopy(self.memory),'w'+str(w));self.balance=0.;self.diffs=0;self.reviews=0
 def comp(self,c):
  incumbent=acts(self.before(c)[0],c);W,mem,tag=self.challenge;new=acts(self.net.prevalue(c,mem.read(c),W),c);return incumbent,new
 def verdict(self):
  self.rev+=1;won=self.balance>0
  if won:self.live,self.keepmem,self.tag=self.challenge;self.ad+=1
  return [self.challenge[2],self.reviews,self.diffs,self.balance,bool(won),self.tag]
def worker(args):
 i,root,clocked,sec,SN,seed,wire=args;c=j(S4/'run1'/'start.json')['cfg'];c['starts'].update(SN);c['seed']=seed;W,lib,ip,early,late=sameC((c,root),i,None)
 bank=pk(S4/'reuse_pr1'/'banks.pkl')[i];r=pk(S4/'public_fit'/'model.pkl');rules=pk(S4/'recipient_fit'/'hypotheses.pkl');ag={k:Agent.load(PRE/'feedback_v403'/str(i)/k) for k in 'UT'};old=pk(PRE/'run1'/str(i)/'min10.pkl');N=pk(P5/'warm1'/'initial.pkl');ll={k:{s:Line(N) for s in ROLES} for k in 'UT'};total=Counter();upstream=Counter();bw=1 if wire else 4;info=[]
 def panel(ph,w):
  train=ph=='practice';rng=np.random.default_rng(seed+91177*i+27613*w+(0 if train else 905957));Z,_,d,us,vs=W.panel(ph,w,84 if not wire else 60);pre=Counter(us);pre.update(vs);upstream.update(pre);count=Counter()
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    ls=ll[k];z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,c,k,z,b,ph,w,early[k],late[k],f);ix=rng.permutation(np.flatnonzero(z['reach']));nr=(2 if wire else 3) if train else 0;nn=min((3 if wire else 9 if train else 15),(len(ix)-nr)//3);assert nn>0;regular=ix[:nn];partners=ix[nn:3*nn].reshape(nn,2);adm=ix[3*nn:3*nn+nr];cache={};records=[];reviews=[]
    def make(h):
     h=int(h)
     if h not in cache:cache[h]=item(E,h,ag[k],old[k]['default'][0],bank[k],r,rules[i,k])
     return cache[h]
    def run(h,t,jj):
     st,ep,_=make(h);v=shoot(E,h,t,st,ep,jj);rf=E.ref(h,t);return v,rf,facts(rf['bit'],v['bit'],st.g)
    if train:
     if w%bw==0:
      for l in ls.values():l.stage(w)
     for hh in adm:
      h=int(hh);st,ep,_=make(h);E.stage='prospective_policy_trial';sel={s:l.comp(st) for s,l in ls.items()};E.log('admission_intent',h,sel)
      vals={}
      for s,(a0,a1) in sel.items():
       v0,rf,y0=run(h,-1,a0);v1,_,y1=run(h,-1,a1);L=ls[s];delta=float(u(y1)-u(y0));L.balance+=delta;L.diffs+=int(a1!=a0);L.reviews+=1;vals[s]=[v0['sid'],v1['sid'],rf['sid'],delta]
      reviews.append([h,st.g,sel,vals])
    for h0,pa0 in zip(regular,partners):
     h=int(h0);extras=list(map(int,pa0));st,ep,rule=make(h);a=E.start(h);F={};choices={};commonrand=rng.random(6);coins=rng.integers(0,999999,6).tolist()
     # The task and the randomly selected supplementary roots are distinct; no completed trajectory exists at intake.
     for s,L in ls.items():
      PV,km=L.before(st);F[s]=[PV,km];choices[s]=acts(PV,st)
     E.stage='first_decision';E.log('intake',h,st.b,st.p,st.z,rule,extras,choices,[L.tag for L in ls.values()]);cdata={};shade={}
     for s,L in ls.items():
      PV,km=F[s];first=choices[s];E.stage='first_work';vv,rf,y0=run(h,-1,first);failed=not bool(y0[2]);offer=bool(failed and st.z is not None);m=L.memory.read(st);X=st.features(km);rx=router_x(st,m,first,y0);adv=L.net.route(rx);p=(.5 if w<3 else (.8 if adv>0 else .2)) if train else float(adv>0);paired=bool(offer and (s=='simple' or (s in ('feedback','terminal') and commonrand[0]<p)))
      E.stage='choose_practice';E.log('routing',h,s,first,vv['sid'],rf['sid'],offer,p,adv,paired);trainrows=[(st,km,first,y0)];experience=[(X[first],y0-PV[first])];extra=[];ob=None;alternate=None
      if paired:
       E.stage='conditional_whole_trial';seq=[run(h,0,jj) for jj in range(3)];tr=[v[0] for v in seq];ref=seq[0][1];ob=witness(st,tr,ref['bit'],rule);extra=[*[v['sid'] for v in tr],ref['sid']];mval=L.net.postvalue(st,m,ob,True);tval=L.net.postvalue(st,m,ob,False);FOL=acts(ob[0],st);rich=acts(mval,st);ter=acts(tval,st);pick=rich if s=='feedback' else ter if s=='terminal' else FOL
       alternate=dict(local=rich,terminal=ter,follow=FOL,raw=2,base=0,first=first);now=mval if s=='feedback' else tval if s=='terminal' else ob[0];trainrows.extend((st,km,jj,ob[0][jj]) for jj in st.unique)
      else:
       E.stage='fresh_ordinary_practice'
       for ia,hh in enumerate(extras):
        ss,_,_=make(hh);v0,m0=L.before(ss);ix0=acts(v0,ss) if commonrand[2+ia]>.35 else ss.unique[coins[ia]%len(ss.unique)]
        ev,er,yy=run(hh,-1,ix0);extra.append([hh,ix0,ev['sid'],er['sid']]);trainrows.append((ss,m0,ix0,yy));experience.append((ss.features(m0)[ix0],yy-v0[ix0]))
       now=fresh_adjust(X,PV,experience);pick=acts(now,st) if failed else first
      # Exploration on confirmed whole alternatives during training only; the archived trace and any tests are never a permanent instruction.
      greedy=pick
      if train and paired and commonrand[4]<.12:pick=st.unique[coins[3]%len(st.unique)]
      E.stage='lock_for_revisit';E.log('retain',h,s,pick,greedy,extra,alternate)
      cf=None
      if not train and offer and s=='feedback':
       # A separate observer settles both fixed-budget practice choices after the LIVE choice is locked.
       # Its readout is committed BEFORE any revisit; only the live choice is passed to the ordinary actor.
       E.stage='counterfactual_practice_only'
       if paired:po=ob;pe=extra;fresh=None
       else:
        trip=[run(h,0,jj) for jj in range(3)];ref2=trip[0][1];po=witness(st,[v[0] for v in trip],ref2['bit'],rule);pe=[*[v[0]['sid'] for v in trip],ref2['sid']];fresh=pick
       if fresh is None:
        ex2=[(X[first],y0-PV[first])];fe=[]
        for ia,hh in enumerate(extras):
         ss,_,_=make(hh);v0,m0=L.before(ss);i2=acts(v0,ss) if commonrand[2+ia]>.35 else ss.unique[coins[ia]%len(ss.unique)];ev,er,yy=run(hh,-1,i2);fe.append([hh,i2,ev['sid'],er['sid']]);ex2.append((ss.features(m0)[i2],yy-v0[i2]))
        fresh=acts(fresh_adjust(X,PV,ex2),st)
       else:fe=extra
       at={n:acts(L.net.postvalue(st,m,po,rich),st) for n,rich in [('rich',True),('terminal',False)]};at['simple']=acts(po[0],st);at['fresh']=fresh;at['base']=0
       assert at['rich' if paired else 'fresh']==pick
       cf=dict(paid=pe,fresh=fe,choices=at);E.log('audit_branches_locked',h,s,cf)
      E.stage='actual_revisit';ve,re,y1=run(h,1,pick);detailed=None
      if ob is not None:detailed=[ob[0],ob[1][:,-7:],ob[2]]
      cdata[s]=dict(first=first,sid=vv['sid'],ref=rf['sid'],y0=y0,failed=failed,offer=offer,adv=adv,prob=p,paired=paired,extra=extra,obs=detailed,greedy=greedy,pick=pick,alt=alternate,prev=PV,pred=now,live=L.tag,nmem=L.keepmem.n,read=m.tolist(),revisit=[ve['sid'],re['sid']],y1=y1)
      if cf is not None:cdata[s]['cf']=cf
      if train:
       for cc,mm,sel,yy in trainrows:L.net.preadd(cc,mm,sel,yy)
       L.net.preadd(st,km,pick,y1)
       if paired:
        L.net.postadd(st,m,ob,pick,y1);dy=u(ob[0]);lm=ob[1][1];L.memory.add(st,[dy[1]-dy[0],dy[2]-dy[1],ob[2] if s=='feedback' else 0.,lm[-3] if s=='feedback' else 0.])
       if offer and s in ('feedback','terminal'):L.net.routeadd(rx,paired,p,float(u(y1)-u(y0)))
     held=[]
     if not train:
      E.stage='outside_all_learners'
      for t in (1,2,3,4):
       tr=[run(h,t,jj) for jj in range(3)];held.append([t,tr[0][1]['sid'],*[v[0]['sid'] for v in tr]])
      # Anchors on exact same natural intake/declared goal, after everyone's full decision.
      tr=[run(h,-1,jj) for jj in range(3)];nat=[tr[0][1]['sid'],*[v[0]['sid'] for v in tr]]
     else:nat=None
     records.append(dict(h=h,rt=a['rt'],goal=st.g,menu=codes(ep.menu),B=st.b,P=st.p,edit=st.z,rule=rule,extras=extras,groups=cdata,hold=held,natural=nat))
    end={}
    if train:
     for s,L in ls.items():
      L.net.seal()
      if (w+1)%bw==0:end[s]=L.verdict()
    put(d/(k+'_cases.json'),dict(records=records,reviews=reviews,admissions=end));count.update(E.ct)
  put(d/'usage.json',dict(native=count,screen=pre));total.update(count)
 def snap(tag,w):
  save(W.d/(tag+'.pkl'),{k:{s:(L.live,L.keepmem,L.net,L.memory,L.tag) for s,L in group.items()} for k,group in ll.items()});put(W.d/(tag+'.json'),dict(waves=w,counts=total,states={k:{s:[L.ad,L.rev,L.memory.n,L.tag,L.net.adv.n,L.pre.n if hasattr(L,'pre') else L.net.pre.n] for s,L in group.items()} for k,group in ll.items()}))
 t=time.monotonic();w=0
 while w<(2 if wire else 900) and (w==0 or time.monotonic()-t<sec):
  panel('practice',w);w+=1
  if w==1:info.append([w,time.monotonic()-t])
  for name,sec0 in [('min10',600),('min20',1200)]:
   if time.monotonic()-t>=sec0 and not (W.d/(name+'.json')).exists():snap(name,w)
 elapsed=time.monotonic()-t;snap('last',w);put(W.d/'training.json',dict(waves=w,seconds=elapsed,first=info,done=True))
 for z in range(1 if wire else 8):panel('blind',z)
 return dict(source=i,training=w,seconds=elapsed,native=total,screen=upstream)
def main():
 out=P5/sys.argv[1];out.mkdir();wire='--wire' in sys.argv;S=[2] if wire else list(range(8));seed=405789 if wire else 405733;rs=23301000000 if wire else 22901000000;ss=dict(practice=rs,blind=rs+200000000);sec=6 if wire else 1800;put(out/'start.json',dict(new_roots=ss,seconds=sec,sources=S,code={n:hashlib.sha256((P5/n).read_bytes()).hexdigest() for n in ('PROTOCOL.md','value405.py','bridge405.py','online405.py')},warm=hashlib.sha256((P5/'warm1'/'initial.pkl').read_bytes()).hexdigest(),seed=seed));t=time.monotonic()
 with ProcessPoolExecutor(len(S)) as ex:res=list(ex.map(worker,[(i,out,not wire,sec,ss,seed,wire) for i in S]))
 put(out/'exit.json',dict(complete=True,workers=res,wall=time.monotonic()-t))
if __name__=='__main__':main()

