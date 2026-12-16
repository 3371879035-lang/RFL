from common414 import *
from actor414 import Actor,ARMS,plan,observe
def first_plans(j,M,oq,s,rnd):
 ctx,x=encode(j.tr,j.r['g'],j.opts,j.ps);pi,P=M.law(ctx,x);w=observe(pi,P,j.q,symbol(oq));full=plan(P,w,j.q,oq[1]);atomic=plan(P[:,:6],w,j.q,oq[1]);fa=full['a'];ga=full['g'];aa=atomic['a']
 a=dict(whole=fa,committed=fa,atomic=aa,greedy=ga,repeat=fa,uniform=int(rnd[0]),v411=int(s))
 fixed=int(full['fixed'][fa]);rb=int(rnd[1])
 routes={'whole':full['branch'][fa].tolist(),'committed':[fixed]*16,'atomic':atomic['branch'][aa].tolist(),'greedy':full['branch'][ga].tolist(),'repeat':[fa]*16,'uniform':[rb]*16}
 noms=sorted({fa,fixed,*routes['whole']});forecasts={n:(w@P[:,n,:]).tolist() for n in noms}
 return a,routes,dict(weights=w.tolist(),forecasts=forecasts,value=float(full['values'][fa]),information=float(full['info'][fa]),qnext=sorted(set(routes['whole'])),random_pair=list(map(int,rnd)))
def wave(E,z,L,old,md,head,M,rg,pr,wire):
 cases=[];jobs=[];ct=Counter()
 for n,hh in enumerate(rg.permutation(np.flatnonzero(z['reach']))[:(8 if wire else 32)]):
  r,pack=ordinary(E,L,z,int(hh),old,rg);cases.append(r);r['n']=n;ct.update(ordinary=1,failed=r['failed'])
  if pack is None:continue
  j=Job(E,r,pack,md);q=j.q;h=r['h'];E.stage='issue_first';E.log('first414',h,q);E.stage='first';one=j.tour(0,[q]);oq=one['y'][q];s,_=j.ct.first(oq);picks=pr.integers(len(j.ps),size=2);A,routes,fore=first_plans(j,M,oq,s,picks)
  E.stage='before_second';E.log('nominate414',h,A,routes,fore);E.stage='second';two=j.tour(1,A.values());B={}
  for arm in ARMS:
   a=A[arm];v=two['y'][a];o=symbol(v)
   if arm=='v411':
    k=Question(j.ct,oq,v);B[arm]=int(k.pick(k.score(head,'full')))
   else:B[arm]=int(routes[arm][o])
  E.stage='before_third';E.log('respond414',h,B,{arm:two['y'][A[arm]] for arm in ARMS});E.stage='third';three=j.tour(2,B.values());keep={}
  for arm in ARMS:
   a,b=A[arm],B[arm];keep[arm]=int(samekeep(q,oq[1],a,two['y'][a][1],b,three['y'][b][1]))
  E.stage='policy_lock';E.log('lock414',h,keep);census=n%8==0;r.update(q=q,s0=int(s),first_test=one,second=two,third=three,A=A,B=B,lock=keep,routes=routes,fore=fore,census=census);jobs.append((r,j));ct.update(eligible=1,census=census)
 E.stage='sealed';E.log('endwave414',-1,[[r['h'],r['lock']] for r,j in jobs]);E.stage='held'
 for r,j in jobs:
  menu=range(len(j.ps)) if r['census'] else sorted({r['q'],*r['A'].values(),*r['B'].values()});r['held']=[j.tour(t,menu) for t in range(4,12)]
 return cases,ct
def worker(v):
 i,out,wire=v;c,S,lib,ip,e,l,md,head,L,old=setup(i,out,wire);M=Actor(H/'fit1'/'response_profiles.npz');ct=Counter();cost=Counter();start=time.monotonic()
 for w in range(1 if wire else 6):
  Z,_,dp,aa,bb=S.panel('blind',w,84)
  with gzip.open(dp/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];ref,_=ev.V.public_rule(z,lib[k],ip[k]);E=Board(S,c,k,z,ref,'blind',w,e[k],l[k],f);rg=np.random.default_rng(seed(i,k,w,wire,'blind'));pr=np.random.default_rng(seed(i,k,w,wire,'blind',737651))
    rows,cnt=wave(E,z,L[k],old[k],md[k],head,M,rg,pr,wire);dump(dp/(k+'_cases.json'),rows);ct.update(cnt);cost.update(E.ct)
  dump(dp/'setup.json',dict(ordinary=aa,aux=bb))
 return dict(i=i,seconds=time.monotonic()-start,counts=ct,physical=cost)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=H/('wire_exam1' if wire else 'blind1');mf=H/'fit1'/'response_profiles.npz';assert read(mf.parent/'exit.json')['model']==sha(mf)
 if not wire:assert read(H/'wire_exam1'/'audit.json')['complete']
 begin(out);ids=[0] if wire else list(range(8));t=time.monotonic();dump(out/'start.json',dict(mode='wire' if wire else 'formal',ids=ids,model=sha(mf),sha={f:sha(H/f) for f in ('features414.py','common414.py','MODEL.md','PROTOCOL.md','actor414.py','exam414.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-t,workers=rr));print([(a['i'],a['counts']) for a in rr])

