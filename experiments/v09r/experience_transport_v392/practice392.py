from learner392 import *
from field391 import Study391,B
from program391 import livefeatures
def arch(i,k):
 with np.load(E/'archive'/f'{i}.npz') as f:return {n[2:]:f[n] for n in f.files if n.startswith(k+'_')}
def screens(i,k,gap=0):return 3925001+i*12763+int(k=='T')*3583+gap
def addcount(c,k,**vals):c.update({k+'/'+n:int(v) for n,v in vals.items()})
def signed_view(b,z,g):return yscore(np.asarray(b)[...,None],z,np.asarray(g)[...,None])
def policy_save(path,z):
 with path.open('xb') as f:torch.save(z,f)
def policy_load(path):return torch.load(path,map_location='cpu',weights_only=False)
class Study:
 def __init__(self,i,c,r):
  B.setup_cpu();torch.set_num_threads(1);self.i=i;self.c=c;self.base=Study391(i,c,r);self.s=self.base.s;self.d=self.base.d;self.md={k:models(i,k) for k in K}
  self.L={};self.keep={};self.gen={};self.credit=Counter();self.trial={};self.checked=[]
  for k in K:
   z=Learner(c,arch(i,k),screens(i,k))
   for a in ARMS:
    m=copy.deepcopy(z);self.L[k,a]=m;self.keep[k,a]=Actor.unpack(z.pack());self.gen[k,a]=-1
  self.snap('initial')
 def snap(self,name):
  policy_save(self.d/(name+'.pt'),{k+'/'+a:dict(current=m.pack(),kept=self.keep[k,a].pack(),kept_gen=self.gen[k,a],steps=m.steps,tree_fits=m.fits,learned_examples=sum(len(z['x']) for z in m.fresh)) for (k,a),m in self.L.items()})
 def block(self,ph,j):
  c=self.c;pr=ph=='practice';part= 'discover' if pr and j%c['cycle']<c['cycle']-2 else 'jury' if pr and j%c['cycle']==c['cycle']-2 else 'check' if pr else ph
  sites,P,up=self.s.public_sites(ph,j);dd=self.d/f'{j:03}_{ph}';cost=Counter({'up/'+k:int(v) for k,v in up.items()});before={};Z={};sf=self.s;cache={};routes={};feed={};fore={};allplans={};measures={}
  for k in K:
   z=sites[k];ab,ca,pre=self.base.candidates(k,z);ids=z['ids'];role,u=orient(ids,pre,*self.md[k],self.i);rng=np.random.default_rng(screens(self.i,k,32719*j+{'practice':0,'trial':556021,'blind':312991}[ph]));kk=rng.permutation(len(ids))[:c['pool']] if pr else np.arange(len(ids));p0=pre[kk];n=len(kk);zz=dict(kk=kk,ids=ids[kk],g=z['g'][kk],ab=ab[kk],pre=p0,u=u[kk],role=role[kk],ky=np.array([z['ky'][h] for h in kk],int));Z[k]=zz
   before.update({k+'_'+name:v for name,v in zz.items()})
  npz(dd/'before_scout.npz',**before)
  with gzip.open(dd/'public_receipts.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
   def scout(k,i,u):
    z=Z[k];ky=tuple(map(int,z['ky'][i]))+(int(z['ab'][i,u]),)
    if ky not in cache:
     obs,sub,exe=sf.open_prefix(ky[0],ky[1:]);assert obs[:4]==sites[k]['O'][z['kk'][i]] and len(sub)==4;cache[ky]=obs,sub,exe;log.write(json.dumps([ky,obs,sub,exe],separators=(',',':'))+'\n');cost['physical_prefix_steps']+=len(sub)
    return ky,cache[ky]
   # Buy ONLY naturally reached t4 before using the learner to select any questions.
   for k in K:
    z=Z[k];n=len(z['ids']);u=z['u'];obs=np.zeros((n,2,len(LIVE_NAMES)),np.float32);ok=np.zeros((n,2),bool);nom=np.full((n,2),-1,int)
    for i,a in enumerate(u):
     _,(o,s,e)=scout(k,i,a)
     if len(o)==5:ok[i,a]=True;nom[i,a]=o[4][9];obs[i,a]=livefeatures(o[3],o[4],s[-1],e[-1])
    x,inc=extract(z['pre'],obs,ok,nom,z['role'],u,*self.md[k]);z.update(x=x,inc=inc,ok=ok[np.arange(n),u],nom=nom[np.arange(n),u]);idx=np.flatnonzero(z['ok']);z['eligible']=idx;actual_own=np.maximum(inc,0);t=k+'_';fore.update({t+n0:z[n0] for n0 in ('x','inc','ok','nom')})
    for a in ARMS:
     m=self.L[k,a];nm=k+'/'+a;fc=m.forward(x,actual_own);old=self.keep[k,a].forward(x,actual_own);feed[nm]=fc
     for tag,y in [('cur',fc),('kept',old)]:
      for n0 in ('cmd','pred','action','which','snode','jnode'):fore[t+a+'_'+tag+'_'+n0]=y[n0]
     if pr:
      curr=self.credit[nm]+c['credit']-4*n;self.credit[nm]=curr;addcount(cost,nm,allowance=c['credit'],pool=n,preview=4*n);rr=screens(self.i,k,133*j+39243);mode=a if part=='discover' else 'ordinary';cards=top_questions(m,x[idx],actual_own[idx],slicing(fc,idx),rr,mode)
      for card in cards:card['h']=[int(idx[h]) for h in card['h']]
      allplans[nm]=dict(mode=mode,opening=curr,plans=cards)
     else:allplans[nm]=dict(mode='full_evaluation',plans=[dict(h=[int(h)]) for h in idx])
   # All ranked questions and complete contingent responses are saved before ANY later branch or terminal of this wave is bought.
   npz(dd/'before_tests.npz',**fore);put(dd/'issued.json',allplans)
   have={};complete={};marks={};tbl={};facts={}
   # Obtain the same literal physical action menu, not two different meanings of 'pass'.
   with gzip.open(dd/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as native:
    def get(ky,request):
     key=ky+(int(request),)
     if key not in routes:
      bits,tr,rc=sf.factorial_route(key[0],key[1:]);assert 4<=len(tr)<=c['max_horizon'] and len(rc)>=4
      if ky in cache:
       o,q,e=cache[ky];assert [v[1] for v in rc[:4]]==q and [v[2] for v in rc[:4]]==e and o[:4]==[v[0]+[v[1]] for v in tr[:4]]
       if len(o)==5:assert tr[4][0]+[tr[4][1]]==o[4] and rc[4][1]==(o[4][9] if request<0 else request)
      routes[key]=(int(bits),len(tr));native.write(json.dumps([key,bits,tr,rc],separators=(',',':'))+'\n');cost['physical_routes']+=1;cost['physical_terminal_steps']+=len(tr)
     return key,routes[key]
    def ticket(k,h,paired):
     ident=k,h,paired
     if ident in have:return have[ident]
     z=Z[k];nat=int(z['u'][h]);nc,_=scout(k,h,nat);o=cache[nc][0];assert len(o)==5;paid={};early=tuple(map(int,z['ky'][h]));ref=early+(int(z['ab'][h,0]),);bkey,base=get(ref,-1);paid[bkey]=base[1];g=int(z['g'][h]);N=[];F=[];paired_ok=False;extras=0
     def group(ky,nom):
      q=[]
      for a in range(4):
       key,(bit,steps)=get(ky,-1 if a==nom else a);paid[key]=steps;q.append(bit)
      return q
     N=group(nc,int(o[-1][9]))
     if paired:
      alt,(ob,req,exe)=scout(k,h,1-nat);extras=len(req);paired_ok=len(ob)==5
      if paired_ok:F=group(alt,int(ob[-1][9]))
      else:
       ky,(bit,st)=get(alt,-1);paid[ky]=st
     record=dict(h=h,root=int(z['ids'][h]),u=nat,role=int(z['role'][h]),goal=g,B=int(base[0]),bn=N,bf=F,paired=paired_ok,terminal_steps=sum(paid.values()),other_prefix=extras,nroutes=len(paid));have[ident]=record;return record
    for k in K:
     z=Z[k];n=len(z['ids']);ok=z['ok'];ids=z['ids']
     for a in ARMS:
      nm=k+'/'+a;m=self.L[k,a];fc=feed[nm];p=allplans[nm];duo=p['mode'] in ('ask','paired','full_evaluation');orders=p['plans'];out=[];idxs=[];cards=[];credit=self.credit[nm];check_d=0
      for card in orders:
       hh=card['h'];maxcost=(8*c['max_horizon']+4 if duo else 5*c['max_horizon'])*len(hh)
       if pr and credit<maxcost:break
       group=[ticket(k,h,duo) for h in hh];payment=sum(v['terminal_steps']+v['other_prefix'] for v in group)
       assert payment<=maxcost
       if pr:credit-=payment
       for v0 in group:addcount(cost,nm,term=v0['terminal_steps'],other_preview=v0['other_prefix'],logical_routes=v0['nroutes'],purchased=1)
       cards.append(dict(number=len(cards),h=hh,cost=payment));out.extend(group);idxs.extend(hh)
      self.credit[nm]=credit;facts[nm]=dict(cards=cards,paid=out,closing=credit);ix=np.asarray(idxs,int)
      if len(ix):
       bn=np.array([v['bn'] for v in out]);b=np.array([v['B'] for v in out]);sf0=np.array([v['bf'] if v['paired'] else [0]*4 for v in out]);g=z['g'][ix];yn=signed_view(b,bn,g);yf=signed_view(b,sf0,g);mask=np.array([v['paired'] for v in out],bool);Y0=yn[np.arange(len(ix)),z['inc'][ix]];oldac=fore[k+'_'+a+'_kept_action'][ix];newac=fc['action'][ix];yy=yn[np.arange(len(ix)),newac];yo=yn[np.arange(len(ix)),oldac];check_d=int((yy-yo).sum());marks[nm]=dict(count=len(ix),new=int(yy.sum()),old=int(yo.sum()),own=int(Y0.sum()),safely_gained=int((yy>0).sum()),lost=int((yy<0).sum()))
       if part=='discover':
        m.fresh.append(dict(ids=ids[ix],x=z['x'][ix],orig=z['inc'][ix],sn=yn,sf=yf,paired=mask));m.fit(c['updates'])
        if (j+1)%c['tree_every']==0 or (j%c['tree_every']==0 and j>0):m.induce()
       elif part=='jury':m.jury(z['x'][ix],z['inc'][ix],yn,slicing(fc,ix));m.judge_now()
       elif part=='check':
        if check_d>0:self.keep[k,a]=Actor.unpack(m.pack());self.gen[k,a]=j
       elif ph=='trial':
        cand='own';best=int(Y0.sum())
        if int(yo.sum())>best:cand='kept';best=int(yo.sum())
        if int(yy.sum())>best:cand='cur'
        self.trial[nm]=cand
      elif ph=='trial':self.trial[nm]='own'
   put(dd/'fact_tickets.json',facts);put(dd/'result.json',dict(part=part,cost=cost,marks=marks,choice=self.trial if ph!='practice' else {},retained_generations={k+'/'+a:v for (k,a),v in self.gen.items()}))
  self.s.free(P)
  return part,cost
