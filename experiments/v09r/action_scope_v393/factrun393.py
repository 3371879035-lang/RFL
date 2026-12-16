from lab393 import *
from prefix393 import past
from fact393 import Ensemble,Experience,Plan,HEAD,EVENTS,events,choose,sub,cat
import copy,time,argparse,traceback
from concurrent.futures import ProcessPoolExecutor
TAGS=('before','remember_active','remember_uniform','archive_more','replay_active','replay_uniform')
def fit_data(i,k):
 t=k+'_';z={name[len(t):]:v for name,v in arr(H/'memory'/f'{i}.npz').items() if name.startswith(t)};p=arr(H/'prefix_history'/f'{i}.npz');assert np.array_equal(z['ids'],p[t+'ids']);z['past']=p[t+'past'];fold=hashcode(z['ids'],393117)%10
 def flat(mask):
  q=sub(z,mask);n=len(q['g']);return dict(x=q['xx'].reshape(2*n,-1),past=q['past'].repeat(2,0),g=q['g'].repeat(2),base=q['base'].reshape(-1),menu=q['menu'].reshape(-1,4),B=q['B'].repeat(2),bits=q['bits'].reshape(-1,4),ids=q['ids'].repeat(2),probe=np.full(n*2,-1,int))
 return flat(fold<6),flat((fold>=6)&(fold<8)),sub(z,fold>=8)
def cards(e,d,score,menu,seed,mode):
 n=len(menu);rng=np.random.default_rng(seed);ii=np.arange(n);eligible=~menu;lo=e.argmin(2);hi=e.argmax(2);span=e.max(2)-e.min(2);prdiff=d.max(2)-d.min(2);raw=(d.max(2)>0)!=(d.min(2)>0);potential=e[:,:,:,7:9].max((2,3));val=span*(.12+potential+prdiff)[:,:,None]*(1+raw[:,:,None])/(1+abs(score[:,:,None]));val=np.where(eligible[:,:,None],val,-np.inf);amax=val.max(2).argmax(1);e0=val.argmax(2);left=[int(h) for h in rng.permutation(n) if eligible[h].any()];out=[]
 while left:
  uniform=mode=='uniform' or len(out)%4==3;h=left[0] if uniform else max(left,key=lambda h:val[h,amax[h]].max());left.remove(h);a=int(rng.choice(np.flatnonzero(eligible[h]))) if uniform else int(amax[h]);ev=int(e0[h,a]);L=int(lo[h,a,ev]);R=int(hi[h,a,ev]);out.append(dict(h=h,a=a,event=ev,low=L,high=R,prob=[float(e[h,a,L,ev]),float(e[h,a,R,ev])],net=d[h,a].tolist(),practical=float(score[h,a]),priority=float(val[h,a,ev]),random=uniform))
 return out
def savefirst(path,kd):npz(path,**{k+'_'+nm:v for k,z in kd.items() for nm,v in z.items() if nm in ('ids','g','ab','role','u','p0','px','pre','ky','past','draw','audit','who','ch')})
def real(st,k,z,h,actor,f,md,log,tag):
 p=int(actor.first(z['px'][h:h+1],z['p0'][h:h+1])[0]);ky=tuple(map(int,z['ky'][h]));ep=B.p.Port(*st.s.native_args(ky[0]),when=-1,move=None);o=[];sb=[];xe=[];tid=[k,int(h),tag,ky[0]]
 def ob():v,n=ep.public();return [*v,int(n)]
 def step(t,a):
  nom=o[-1][9];a=nom if a<0 else int(a);ep.when=t;ep.move=None if a==nom else a;ep.step();rc=ep.receipt;assert rc['submitted']==a;sb.append(a);xe.append(int(rc['executed']))
 for j,a in enumerate(ky[1:]):o.append(ob());step(j,a)
 o.append(ob());assert o==z['O'][h].tolist() and sb==z['Q'][h].tolist() and xe==z['A'][h].tolist();hp=past(o,sb,xe);write(log,[tid,'first',p,int(z['ab'][h,p]),o[-1]]);step(3,int(z['ab'][h,p]));a=-1
 if ep.live:
  o.append(ob());ov=np.zeros((1,2,len(LIVE_NAMES)),np.float32);ok=np.zeros((1,2),bool);nm=np.full((1,2),-1,int);ov[0,p]=livefeatures(o[3],o[4],sb[3],xe[3]);ok[0,p]=True;nm[0,p]=o[4][9];X,b,M,_,_=sx_view(f,md,z,ov,nm,ok,np.array([h]),np.array([p]));g=z['g'][h:h+1];e,d=actor.net.predict(X,hp[None],g,b);a=int(actor.act(e,d,g,b,M)[0]);write(log,[tid,'late',sb[3],xe[3],o[-1],int(b[0]),a,d[0,a].tolist()]);step(4,a)
 te=ep.finish();write(log,[tid,'end',int(te.result),len(te.trace),pub(te),sb,xe]);return dict(h=int(h),root=ky[0],actor=tag,p=p,cmd=a,bits=int(te.result),steps=len(te.trace))
class Work:
 def __init__(self,i,c,r,w):
  self.w=w;self.i=i;self.c=c;self.r=r;B.setup_cpu();torch.set_num_threads(1);self.st=Study391(i,c,r);self.d=self.st.d;self.f={k:load_f(i,k) for k in K};self.md=glob(i);self.train={};self.models={};self.paid={};self.co=Counter();self.opt={};self.cash=Counter();self.net0={};self.cals={};self.data={};self.ag={}
  for n,k in enumerate(K):
   fit,cal,early=fit_data(i,k);self.data[k]=fit,cal,early;seed=c['seed']+i*1197+n*377;net=Ensemble(fit,seed);self.train[k+'/initial']=net.train(fit,seed+71,18 if w else 400);self.net0[k]=net;ca=Experience(cal,net);self.cals[k,'before']=ca
   for arm in ('active','uniform'):self.cals[k,arm]=copy.deepcopy(ca);self.paid[k,arm]=[]
  policy_save(self.d/'prior_before_inquiry.pt',{k:net.state() for k,net in self.net0.items()})
 def panels(self,ph,j):
  P=self.st.s.public_sites(ph,j);sites,state,up=P;d=self.d/f'{j:03}_{ph}';Q={};rng=np.random.default_rng(self.c['lottery']+self.i*1011+j*737+int(ph=='blind')*4973)
  for k in K:
   ix=rng.permutation(len(sites[k]['ids']))[:42] if ph=='practice' else np.arange(len(sites[k]['ids']));z=init_views(self.st,k,sites,ix,self.md[k],self.f[k]);n=len(ix);z['past']=np.stack([past(o,sub_,xe) for o,sub_,xe in zip(z['O'],z['Q'],z['A'])]);z['draw']=np.where(rng.integers(2,size=n)==0,z['p0'],1-z['p0']);Q[k]=z
   if ph!='practice':
    z['audit']=np.sort(rng.choice(n,(n+11)//12,replace=False));z['who']=rng.integers(len(TAGS),size=len(z['audit']))
  savefirst(d/'public_first.npz',Q);return Q,state,d
 def inquire(self,j):
  Q,state,d=self.panels('practice',j);Z={};issued={};before={};pack={};post={}
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as raw:
   lab=Lab(self.st,raw)
   for k,z in Q.items():
    n=len(z['ids']);ii=np.arange(n);p=z['draw'];ss=lab.scout(z,self.f[k],self.md[k],[(int(pp),) for pp in p]);b=np.maximum(ss['base'][ii,p],0);x=ss['xx'][ii,p];m=ss['menu'][ii,p];g=z['g'];e,dd=self.net0[k].predict(x,z['past'],g,b);seed=self.c['seed']+self.i*1231+j*2039+int(k=='T')*59;Z[k]=(ss,x,b,m,e,dd);before.update({k+'_'+k0:v for k0,v in dict(x=x,base=b,menu=m,reach=ss['reach'],nom=ss['nom'],e=e,delta=dd).items()})
    for a in ('before','active','uniform'):
     ca=self.cals[k,a];s,leaf=ca.scores(e,dd,g,b);before[k+'_'+a+'_estimate']=s;before[k+'_'+a+'_leaf']=leaf;issued[k+'/'+a]=cards(e,dd,s,m,seed,'active' if a=='before' else a)
   npz(d/'before_test.npz',**before);put(d/'proposed_experiments.json',issued)
   for k,z in Q.items():
    ss,x,b,menu,e,dd=Z[k];n=len(z['ids'])
    for arm in ('active','uniform'):
     name=k+'/'+arm;self.cash[name]+=1400-4*n;opening=self.cash[name];self.co['inquiry/'+name+'/preview']+=4*n;self.co['inquiry/'+name+'/allowance']+=1400;out=[];new=[]
     for q in issued[name]:
      if self.cash[name]<42:break
      h=q['h'];a=q['a'];p=int(z['draw'][h]);v=lab.buy(z,ss,h,{p:[b[h],a]});bit=np.array(v['bt'][p]);role=int(hashcode([v['root']],393719)[0]%5);assert bit[a]>=0 and bit[b[h]]>=0;out.append(v);new.append(dict(x=x[h:h+1],past=z['past'][h:h+1],base=b[h:h+1],g=z['g'][h:h+1],menu=menu[h:h+1],B=np.array([v['B']]),bits=bit[None],ids=z['ids'][h:h+1],probe=np.array([a]),fold=np.array([role])));self.cash[name]-=v['bill'];self.co['inquiry/'+name+'/steps']+=v['bill']
     if new:
      nn0=cat(new);self.paid[k,arm].append(nn0);calrows=nn0['fold']>=3
      if np.any(calrows):self.cals[k,arm].observe(sub(nn0,calrows),net=self.net0[k])
     pack[name]=dict(opening=opening,closing=self.cash[name],rows=out);new_x=self.cals[k,arm].scores(e,dd,z['g'],b)[0];post[name]=dict(same_panel_changed=int((choose(new_x,menu,b)!=choose(before[k+'_'+arm+'_estimate'],menu,b)).sum()))
   put(d/'bought.json',pack);put(d/'after_evidence.json',post);self.co.update({'inquiry/'+s:v for s,v in lab.cost.items()})
  self.st.s.free(state)
 def consolidate(self):
  for n,k in enumerate(K):
   ft,ca,ear=self.data[k];net=self.net0[k];o=self.cals[k,'before'];plans={name:Plan(net,o,which) for which,name in enumerate(HEAD)};plans['before']=Plan(net,o)
   for a in ('active','uniform'):plans['remember_'+a]=Plan(net,self.cals[k,a])
   fresh={a:cat(self.paid[k,a]) for a in ('active','uniform')};npz(self.d/(k+'_personal_comparisons.npz'),**{a+'_'+t:y for a,rr in fresh.items() for t,y in rr.items() if t!='x'})
   for nm,arm,use in [('archive_more','active',False),('replay_active','active',True),('replay_uniform','uniform',True)]:
    data=fresh[arm];af=sub(data,data['fold']<3);ac=sub(data,data['fold']>=3);assert not set(af['ids']).intersection(ac['ids']);m=copy.deepcopy(net);seed=self.c['seed']+self.i*967+n*129+99;self.train[k+'/'+nm]=m.train(ft,seed,10 if self.w else 96,fresh=af if use else None,reference=af);cal=Experience(ca,m);cal.observe(ac,net=m);plans[nm]=Plan(m,cal);policy_save(self.d/(k+'_'+nm+'.pt'),m.state())
   for nm,m in plans.items():m.early_fit(ear)
   self.models[k]=plans
  put(self.d/'fit.json',self.train);policy_save(self.d/'whole_rules_before_trial.pt',{k+'/'+nm:dict(cal=m.cal.pack(),early=m.early.nodes,mode=m.mode) for k,z in self.models.items() for nm,m in z.items()})
 def evaluate(self,ph,j):
  Q,state,d=self.panels(ph,j);before={};late={};ends={};actual={};summary={};md=self.models;S0={};acts={};wa={}
  with gzip.open(d/'uninterrupted.jsonl.gz','xt',encoding='utf8',compresslevel=1) as lg,gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as raw:
   lab=Lab(self.st,raw)
   for k,z in Q.items():
    for name,m in md[k].items():before[k+'_'+name]=m.first(z['px'],z['p0'])
   npz(d/'committed_first.npz',**before)
   for k,z in Q.items():
    wa[k]=[]
    for h,who in zip(z['audit'],z['who']):
     name=TAGS[who];v=real(self.st,k,z,int(h),md[k][name],self.f[k],self.md[k],lg,name);wa[k].append(v);self.co[ph+'/services']+=1;self.co[ph+'/service_steps']+=v['steps']
    n=len(z['g']);ii=np.arange(n);ss=lab.scout(z,self.f[k],self.md[k],[(0,1)]*n);S0[k]=ss;b=np.maximum(ss['base'],0);rawx=ss['xx'].reshape(2*n,-1);g=z['g'].repeat(2);preh=z['past'].repeat(2,0);cache={};AC={'old':np.c_[z['p0'],b[ii,z['p0']]],'reference':np.c_[np.zeros(n,int),np.maximum(0,ss['nom'][:,0])]};late.update({k+'_'+nm:v for nm,v in ss.items()})
    for nm,m in md[k].items():
     key=id(m.net)
     if key not in cache:cache[key]=m.net.predict(rawx,preh,g,b.reshape(-1))
     e,dl=cache[key];cmd=m.act(e,dl,g,b.reshape(-1),ss['menu'].reshape(-1,4)).reshape(n,2);p=before[k+'_'+nm];AC[nm]=np.c_[p,cmd[ii,p]];AC[nm+'_fixed']=np.c_[z['p0'],cmd[ii,z['p0']]]
     if nm in ('before','archive_more','replay_active','replay_uniform'):
      late[k+'_'+nm+'_e']=e.reshape(n,2,4,4,-1);late[k+'_'+nm+'_d']=dl.reshape(n,2,4,4)
    if ph=='blind':AC['selected']=AC[self.opt[k]]
    acts[k]=AC;late.update({k+'_plan_'+nm:v for nm,v in AC.items()})
   npz(d/'committed_responses.npz',**late);put(d/'first_attempts.json',wa)
   for k,z in Q.items():
    ss=S0[k];n=len(z['g']);ii=np.arange(n);full=[lab.buy(z,ss,h,{0:range(4),1:range(4)}) for h in range(n)];actual[k]=full;Y=np.stack([outcomes(q) for q in full]);ys={nm:Y[ii,a[:,0],a[:,1]].astype(int) for nm,a in acts[k].items()};old=ys['old'];summary[k]={}
    for nm,y in ys.items():summary[k][nm]=dict(n=n,net=int(y.sum()),safe=int((y>0).sum()),lost=int((y<0).sum()),help=int((y>old).sum()),hurt=int((y<old).sum()),relative=int((y-old).sum()))
    for v in wa[k]:
     h=v['h'];p,aa=map(int,acts[k][v['actor']][h]);qq=full[h];assert p==v['p'] and (v['cmd']==aa if ss['reach'][h,p] else v['cmd']==-1) and v['bits']==(qq['bt'][p][aa] if ss['reach'][h,p] else qq['ended'][str(p)])
    if ph=='trial':self.opt[k]=max(('old',)+TAGS,key=lambda tag:ys[tag].sum())
   put(d/'actual.json',actual);put(d/'outcome.json',summary);self.co.update({ph+'/'+key:val for key,val in lab.cost.items()})
  self.st.s.free(state);return summary
def job(args):
 i,c,r,w=args;st=Work(i,c,r,w)
 for j in range(2 if w else 8):st.inquire(j)
 st.consolidate();scores=defaultdict(Counter)
 for ph in ('trial','blind'):
  for j in range(1 if ph=='trial' or w else 2):
   q=st.evaluate(ph,j)
   for k,z in q.items():
    for name,v in z.items():scores[ph+'/'+k+'/'+name].update(v)
  if ph=='trial':put(st.d/'selected_before_blind.json',st.opt)
 q=dict(i=i,cost=st.co,scores=scores,choices=st.opt);put(st.d/'summary.json',q);return q
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;c=js(P392/'run1/start.json')['cfg'];c.update(seed=39387083,lottery=39399877,phases=dict(practice=210 if w else 420,trial=210 if w else 1000,blind=210 if w else 900),starts=dict(practice=2101000000 if w else 2071000000,trial=2107000000 if w else 2077000000,blind=2113000000 if w else 2083000000),sources=[3] if w else list(range(8)));r=H/('fact_wire1' if w else 'fact1');r.mkdir();put(r/'start.json',dict(cfg=c,pins={n:filehash(H/n) for n in ('factrun393.py','fact393.py','FACT_PRACTICE.md','prefix_history/summary.json','memory/index.json','lab393.py')}));ok=False;t=time.monotonic();counts=Counter();scores=defaultdict(Counter);choices=Counter()
 try:
  with ProcessPoolExecutor(max_workers=min(5,len(c['sources']))) as pp:
   for q in pp.map(job,[(i,c,r,w) for i in c['sources']]):
    counts.update(q['cost']);choices.update(k+'/'+v for k,v in q['choices'].items())
    for nm,v in q['scores'].items():scores[nm].update(v)
  put(r/'summary.json',dict(cost=counts,scores=scores,choices=choices));ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-t))
if __name__=='__main__':main()
