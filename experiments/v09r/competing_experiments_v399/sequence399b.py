from study399 import *
from arena388i2 import pub
from concurrent.futures import ProcessPoolExecutor
import argparse,json,hashlib
def putlog(f,*v):V.write(f,list(v))
def onehot(n):return np.eye(4)[n] if n>=0 else np.zeros(4)
def feature(obs,sub,did,t):
 # Public state BEFORE proposed later command, incl. what was asked/executed earlier; never terminal/evaluator state.
 s=np.asarray(obs,float);return np.r_[1.,s[:9]/np.array([14,8,3,10,10,6,12,16,3]),onehot(obs[9]),onehot(sub[5] if len(sub)>5 else -1),onehot(did[5] if len(did)>5 else -1),onehot(sub[-1] if sub else -1),onehot(did[-1] if did else -1),len(sub)/14.]
class Regress:
 def __init__(self,reg=2.):self.x=[];self.y=[];self.reg=reg;self.st=None
 def add(self,x,y):self.x.append(np.array(x));self.y.append(float(y))
 def fit(self):
  if self.y:
   X,Y=np.stack(self.x),np.array(self.y);mu=X.mean(0);sd=X.std(0)+.2;mu[0]=0.;sd[0]=1.;u=(X-mu)/sd;reg=np.eye(X.shape[1])*self.reg;reg[0,0]=.5;self.st=(mu,sd,np.linalg.solve(u.T@u+reg,u.T@Y))
 def pred(self,x):
  if self.st is None:return 0.
  m,s,b=self.st;return float((x-m)/s@b)
class Driver:
 def __init__(self):
  self.xx=None;self.yy=None;self.fitptr=None;self.cnt=0
 def add(self,x,issued,did):
  if self.xx is None:
   self.xx=np.tile(np.eye(len(x))[None],(4,1,1))*2;self.yy=np.zeros((4,len(x),4))
  self.xx[issued]+=np.outer(x,x);self.yy[issued,:,did]+=x;self.cnt+=1
 def fit(self):self.fitptr=np.linalg.solve(self.xx,self.yy)
 def dispatch(self,x,target,nom):
  preds=np.einsum('d,adk->ak',x,self.fitptr);avail=[a for a in range(4) if a!=nom];a=max(avail,key=lambda i:preds[i,target]);return a,float(preds[a,target])
def tracewarm(src,k):
 m=Driver();know=set()
 for j0 in range(14):
  d=BASE/'program1'/str(src)/f'{j0:03}_practice';ob={}
  with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as fl:
   for ln in fl:
    a=json.loads(ln)
    if a[0]!='finish' or a[2]!=k:continue
    _,sid,_,h,rt,late,end,tr,req,did=a
    for t in range(5,len(tr)):
     os=tr[t][0]+[tr[t][1]];sub=req[:t]+[s[1] for s in tr[len(req):t]];hist=[s[2] for s in tr[:t]];asked=req[t] if t<len(req) else tr[t][1];key=(rt,tuple(sub[3:]+[asked]))
     if key in know:continue
     know.add(key);m.add(feature(os,sub,hist,t),asked,tr[t][2])
 m.fit();return m
def util(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
class Arena:
 def __init__(self,W,k,z,b,fl,rf):
  self.W,self.k,self.z,self.b,self.fl,self.nr=W,k,z,b,fl,V.Native(W,rf);self.tr={};self.cache={};self.refs={};self.pv={};self.steps=0;self.psteps=0
 def ref(self,h):
  if h not in self.refs:self.refs[h]=self.nr.run(self.k,self.z,h,'reference','reference')[0]
  return self.refs[h]
 def peek(self,h,e,t):
  ky=h,e,t
  if ky in self.pv:return self.pv[ky]
  s=Session(self.W,self.z,h,int(self.b[h]))
  while s.e.live and len(s.sub)<t:
   at=len(s.sub);o=s.ob();s.send(at,e if at==5 and e>=0 else o[9],o)
  o=s.ob() if s.e.live else None;pr=dict(obs=o,sub=s.sub,did=s.did,x=feature(o,s.sub,s.did,t) if o else None);self.psteps+=len(s.sub);putlog(self.fl,'prefix',self.k,h,int(self.z['ids'][h]),e,t,o,s.sub,s.did);self.pv[ky]=pr;return pr
 def run(self,h,e,t=-1,a=-1):
  ky=(h,e,t,a)
  if ky in self.cache:return self.cache[ky]
  s=Session(self.W,self.z,h,int(self.b[h]));sent=False
  while s.e.live:
   at=len(s.sub);o=s.ob();op=e if at==5 and e>=0 else a if at==t and a>=0 else o[9]
   if at==t:sent=True
   s.send(at,op,o)
  result=s.e.finish();tr=pub(result);sid=len(self.tr)+1;v=dict(id=sid,z=int(result.result),steps=len(tr),fired=sent,got=s.did[t] if sent else None);self.cache[ky]=v;self.tr[sid]=(tr,s.sub,s.did);self.steps+=len(tr);putlog(self.fl,'finish',sid,self.k,h,int(self.z['ids'][h]),e,t,a,v,tr,s.sub,s.did);return v
 def add_receipts(self,driver):
  seen=set()
  for (h,e,t,a),ob in self.cache.items():
   tr,req,exe=self.tr[ob['id']];rt=int(self.z['ids'][h])
   for ix in range(5,len(tr)):
    key=(rt,tuple(req[3:ix+1]))
    if key in seen:continue
    seen.add(key);driver.add(feature(tr[ix][0]+[tr[ix][1]],req[:ix],exe[:ix],ix),req[ix],exe[ix])
  return len(seen)
def pairpack(env,h,t,acts,bb,g,n,flip):
 c=[]
 for b in range(4):
  for a in range(b):
   aa,cc=acts[a],acts[b];ya,yc=util(bb,aa['z'],g),util(bb,cc['z'],g)
   if yc<ya or (yc==ya and flip):bad,good=b,a
   else:bad,good=a,b
   rb,rg=acts[bad],acts[good];tr,wr=env.tr[rb['id']][0],env.tr[rg['id']][0];tt=[u for u in range(6,min(len(tr),len(wr))) if tr[u][2]!=wr[u][2]]
   if not tt:continue
   c.append(dict(h=h,t=t,bad=bad,good=good,ts=tt,gap=abs(ya-yc),delayed=tr[5][2]==wr[5][2] and tr[6][:2]==wr[6][:2],baseline_bad=bad==n))
 return c
def local(env,driver,rank,h,rowbad,rowgood,tm,n,g):
 bt,bs,be=env.tr[rowbad['id']];gt,gs,ge=env.tr[rowgood['id']];ob=bt[tm][0]+[bt[tm][1]];og=gt[tm][0]+[gt[tm][1]];xb=feature(ob,bs[:tm],be[:tm],tm);xg=feature(og,gs[:tm],ge[:tm],tm);a,sc=driver.dispatch(xb,ge[tm],ob[9]);rev,sr=driver.dispatch(xg,be[tm],og[9]);xx=np.r_[1.,xb[1:],xg[1:]-xb[1:],onehot(ge[tm]),onehot(be[tm]),sc,sr,int(g==1),int(be[5]==ge[5]),int(tm==6),int(be[tm-1]!=ge[tm-1])];return dict(time=tm,desired=int(ge[tm]),bad_exec=int(be[tm]),nom_bad=int(ob[9]),nom_good=int(og[9]),literal=int(ge[tm]),inverse=a,reverse=rev,x=xx,xb=xb,xg=xg,score=rank.pred(xx),p_deliver=sc)
def pack(obs):
 return dict(t=obs['time'],goal=obs['desired'],bad=obs['bad_exec'],nom=obs['nom_bad'],inverse=obs['inverse'],reverse=obs['reverse'],rank=obs['score'],x=obs['x'])
def keytag(fl,k,lab):putlog(fl,'stage',k,lab)
def study(args):
 i,C,r=args;W=V.World(i,C,r);home=W.d;lib=V.js(V.LAST/'app1'/str(i)/'library.json');ip={k:V.init394(i,k)['augmented'] for k in K};drivers={k:tracewarm(i,k) for k in K};rank={k:Regress(5) for k in K};prior={k:Regress(5) for k in K};resid={k:Regress(5) for k in K};prior_counts={k:drivers[k].cnt for k in K};score={k:Counter() for k in K};sel={};allcost=Counter();roles=['learned','first','random'];menu=['natural','keep','early_only','before','after','first_after','random_after','always','literal','wrong']
 for ph,j0 in [(p,j) for p,n in [('practice',C['train_waves']),('trial',C['trial_waves']),('blind',C['blind_waves'])] for j in range(n)]:
  if ph=='blind' and j0==0:sel={k:max(menu,key=score[k].get) for k in K};put(home/'selected_before_blind.json',dict(scores=score,selected=sel,menu=menu))
  Z,_,d,up,co=W.panel(ph,j0,C['pool']);cost=Counter({'up/'+n:int(v) for n,v in up.items()});cost.update(co)
  with gzip.open(d/'actual.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fl,gzip.open(d/'ref.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rf:
   for k in K:
    z=Z[k];g=z['g'];b,old=V.public_rule(z,lib[k],ip[k]);env=Arena(W,k,z,b,fl,rf);rng=np.random.default_rng(C['seed']+i*831+j0*223+37*(k=='T')+{'practice':0,'trial':23021,'blind':93482}[ph]);dr=drivers[k];ra,pa,re=rank[k],prior[k],resid[k];arr=rng.permutation(len(b));source,tar=np.array_split(arr,2);keytag(fl,k,'preassign');peek={int(h):env.peek(int(h),-1,5) for h in arr};nat={int(h):p['obs'][9] if p['obs'] else -3 for h,p in peek.items()}
    plans=[]
    for s,t in zip(np.array_split(source,C['tickets']),np.array_split(tar,C['tickets'])):
     opts=[]
     for hh in s:
      h=int(hh);av=[int(d0) for d0 in t if nat[int(d0)]==nat[h] and g[int(d0)]==g[h]]
      if nat[h]>=0 and av:opts.append([h,int(rng.choice(av))])
     if opts:plans.append(dict(options=opts,coins=rng.random(4).tolist()))
    put(d/(k+'_pool.json'),dict(roots=z['ids'],early=b,g=g,nat=nat,source=source,target=tar,plans=plans));keytag(fl,k,'initial_experiments')
    src=set(h for p in plans for h,t in p['options']);ab={h:{a:env.run(h,a) for a in range(4)} for h in sorted(src)};refs={h:env.ref(h) for h in sorted(src)};put(d/(k+'_source_experiments.json'),dict(profiles=ab,refs=refs));tickets=[];props=[];sel_time=[]
    for no,ticket in enumerate(plans):
     pool=[v for h,t in ticket['options'] for v in pairpack(env,h,t,ab[h],refs[h]['bit'],g[h],nat[h],(j0+no)%2)];opt=[p for p in pool if p['gap']>0] or pool
     if opt and (j0+no)%2==0:opt=[p for p in opt if p['delayed']] or opt
     coin=ticket['coins'];s=opt[min(len(opt)-1,int(len(opt)*coin[0]))] if opt else None
     if s is None:
      h,t=ticket['options'][0];tickets.append(dict(h=h,t=t,bad=nat[h],good=nat[h],ts=[],gap=0,delayed=False,baseline_bad=True));props.append([]);sel_time.append({});continue
     h=s['h'];cb=[local(env,dr,ra,h,ab[h][s['bad']],ab[h][s['good']],tm,nat[h],g[h]) for tm in s['ts']];rand=min(len(cb)-1,int(coin[1]*len(cb)));ix={'learned':rand if ph=='practice' and coin[2]<.25 else max(range(len(cb)),key=lambda ix:cb[ix]['score']),'first':0,'random':rand};tickets.append(s);props.append(cb);sel_time.append(ix)
    put(d/(k+'_hypotheses_before_cross.json'),dict(tickets=tickets,candidates=[[pack(t) for t in cb] for cb in props],chosen=sel_time,training=[len(ra.y),len(pa.y),len(re.y)],predictions='stay: own original terminal on each side; exchange: predict the other terminal when actual delivery crosses. Both/neither recorded.'))
    keytag(fl,k,'cross_trial');xx=[];outcomes=[]
    for s,cb,idx in zip(tickets,props,sel_time):
     h,bad,good=s['h'],s['bad'],s['good'];lk={};fs={};bb=refs[h]['bit'];gg=int(g[h]);yw=util(bb,ab[h][bad]['z'],gg);yb=util(bb,ab[h][good]['z'],gg)
     for role,ix in idx.items():
      pc=cb[ix];tm=pc['time'];f=env.run(h,bad,tm,pc['inverse']);rev=env.run(h,good,tm,pc['reverse']);lit=env.run(h,bad,tm,pc['literal']);fdelta=util(bb,f['z'],gg)-yw;rdelta=util(bb,rev['z'],gg)-yb;fy=np.r_[fdelta,-rdelta,(fdelta-rdelta)/2, f['got']==pc['desired'], rev['got']==pc['bad_exec'], f['z']==ab[h][good]['z'],rev['z']==ab[h][bad]['z']];lk[role]=dict(f=f,r=rev,literal=lit,evidence=fy);fs[role]=fy;cost[k+'/'+role+'/probe_steps']+=f['steps']+rev['steps']
     xx.append(lk);outcomes.append(fs)
    put(d/(k+'_cross_facts.json'),xx);keytag(fl,k,'target_live');calls=[];learning=[]
    for s,cb,ix,fy in zip(tickets,props,sel_time,outcomes):
     h,t,bad,good=s['h'],s['t'],s['bad'],s['good'];preds={};learn0={};commands=dict(natural=[nat[t],-1,-1],keep=[bad,-1,-1],early_only=[good,-1,-1])
     for role in roles:
      if role not in ix:continue
      pc=cb[ix[role]];tm=pc['time'];rr=env.peek(t,bad,tm);ev=fy[role];priorf=np.r_[1.,pc['x'][1:],rr['x']-pc['xb'] if rr['x'] is not None else np.zeros_like(pc['xb']),float(rr['obs'] is not None),s['gap']]
      a,pp=dr.dispatch(rr['x'],pc['desired'],rr['obs'][9]) if rr['obs'] is not None else (-1,0.);pre=pa.pred(priorf);ef=np.r_[priorf,ev,pp,ev[0]*np.mean(abs(priorf[-len(pc['xb'])-2:-2]))];ft=pre+ev[0]+re.pred(ef);ew=ev.copy();ew[0]=-ev[0];wrong=pre+ew[0]+re.pred(np.r_[priorf,ew,pp,ew[0]*np.mean(abs(priorf[-len(pc['xb'])-2:-2]))]);v=[bad,tm,a] if a>=0 else [bad,-1,-1];null=[bad,-1,-1];commands['after' if role=='learned' else role+'_after']=v if ft>0 else null
      if role=='learned':commands.update(before=v if pre>0 else null,always=v,literal=[bad,tm,pc['literal']] if a>=0 else null,wrong=v if wrong>0 else null)
      preds[role]=dict(time=tm,live=bool(rr['obs'] is not None),a=a,desired=pc['desired'],before=pre,after=ft,wrong=wrong);learn0[role]=(priorf,ef,v,ev)
     for key in menu:commands.setdefault(key,commands['keep'])
     if ph=='blind':commands['selected']=commands[sel[k]]
     calls.append(dict(h=h,t=t,commands=commands,pred=preds));learning.append(learn0)
    put(d/(k+'_committed_before_target_outcome.json'),calls);keytag(fl,k,'target_choices');result=[]
    for row in calls:
     t=row['t'];result.append({name:env.run(t,*v) for name,v in row['commands'].items()})
    put(d/(k+'_actual_target_actions.json'),result);keytag(fl,k,'settle');sett=[]
    for s,cb,ii,fact,qs,ls,tout in zip(tickets,props,sel_time,xx,calls,learning,result):
     h,t=s['h'],s['t'];bb=env.ref(t);gg=int(g[t]);base=util(bb['bit'],tout['keep']['z'],gg);gains={key:util(bb['bit'],value['z'],gg)-base for key,value in tout.items()};aud={};uniq={}
     for role,(pf,ef,v,ev) in ls.items():
      a=env.run(t,*v);yy=util(bb['bit'],a['z'],gg)-base;aud[role]=a
      if role=='learned' and ph=='practice' and v[1]>=0:pa.add(pf,yy);re.add(ef,yy-qs['pred'][role]['before']-ev[0])
      if ph=='practice' and ii[role] not in uniq:ra.add(cb[ii[role]]['x'],ev[2]);uniq[ii[role]]=1
     sett.append(dict(target_ref=bb,target_scores=gains,extra_tested=aud))
     if ph=='trial':score[k].update(gains)
    if ph=='practice':
     count0=env.add_receipts(dr);dr.fit();ra.fit();pa.fit();re.fit()
    else:count0=0
    put(d/(k+'_settled.json'),dict(cases=sett,new_public_receipts=count0));cost.update(episodes=len(env.tr)+env.nr.n,steps=env.steps+env.nr.steps,prefix_steps=env.psteps,reference=env.nr.n)
  put(d/'cost.json',dict(phase=ph,counts=cost));allcost.update(cost)
 torch.save({k:dict(driver=drivers[k],time=rank[k],before=prior[k],after=resid[k],selected=sel[k]) for k in K},home/'continuation.pt');put(home/'end.json',dict(cost=allcost,initial_dispatch_receipts=prior_counts));return i
def main():
 p=argparse.ArgumentParser();p.add_argument('--wire',action='store_true');w=p.parse_args().wire;C=j(P/'run1/start.json')['cfg'];C.update(j(P/'sequence_contract_b.json'));r=P/('sequence_wire2' if w else 'sequence2');r.mkdir()
 if w:C.update(starts=C['pilot'],sources=[3],workers=1,pool=36,tickets=3,train_waves=2,trial_waves=1,blind_waves=1)
 put(r/'start.json',dict(cfg=C,sha=hashlib.sha256((P/'sequence399b.py').read_bytes()).hexdigest()));t=time.monotonic();ok=False
 try:
  with ProcessPoolExecutor(max_workers=C['workers']) as pool:
   for i in pool.map(study,[(i,C,r) for i in C['sources']]):print('completed source',i,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-t))
if __name__=='__main__':main()

