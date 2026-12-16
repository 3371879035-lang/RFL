from raw414 import load,steps,verify
from common414 import *
from exam414 import first_plans
from actor414 import Actor,ARMS
from types import SimpleNamespace
def worker(v):
 i,out,wire=v;M=Actor(H/'fit1'/'response_profiles.npz');md,head=front(i);pc=Counter();ct=Counter();cost={a:Counter() for a in ARMS};forbidden=set()
 for tag in ('old','new'):
  d=H/('data_'+tag)
  for p in d.glob('*.npz'):
   with np.load(p) as z:forbidden.update(map(int,z['ids']))
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  w=int(dp.name.split('_')[0]);R,S,c=load(dp);pc.update(c)
  for k in 'UT':
   cases=read(dp/(k+'_cases.json'));seal,iseal=S[k,'endwave414',-1];assert seal[4]==[[r['h'],r['lock']] for r in cases if 'q' in r];pr=np.random.default_rng(seed(i,k,w,wire,'blind',737651))
   for n,r in enumerate(cases):
    h=r['h'];g=r['g'];ba,ix=R[k,r['first'][0]];rf,ir=R[k,r['first'][1]];assert r['rt'] not in forbidden and r['n']==n and ba[4:6]==rf[4:6]==[h,-1] and S[k,'issue_B',h][1]<ix<ir and bool(ba[8]&g)!=r['failed']
    ct.update(ordinary=1,failed=r['failed'])
    for a in ARMS:cost[a].update(ordinary_roll=2,ordinary_steps=steps(ba)+steps(rf))
    if 'q' not in r:assert (k,'first414',h) not in S;continue
    assert r['census']==(n%8==0);ct.update(eligible=1,census=r['census'])
    opts=r['opts'];ps=programs(opts);q=r['q'];C=Context(ba[9],g,opts,*md[k]);assert C.q==q
    mq,iq=S[k,'first414',h];ma,ia=S[k,'nominate414',h];mb,ib=S[k,'respond414',h];ml,il=S[k,'lock414',h];assert ir<iq<ia<ib<il<iseal and mq[4]==q and ma[4:]==[r['A'],r['routes'],r['fore']] and mb[4]==r['B'] and ml[4]==r['lock']
    first,second,third=r['first_test'],r['second'],r['third'];p1=verify(R,k,r,first,ps,0,iq,ia,'first');p2=verify(R,k,r,second,ps,1,ia,ib,'second');p3=verify(R,k,r,third,ps,2,ib,il,'third')
    assert set(p1)=={q} and set(p2)==set(r['A'].values()) and set(p3)==set(r['B'].values());oq=first['y'][str(q)];s=C.first(oq)[0];assert s==r['s0']
    j=SimpleNamespace(tr=ba[9],r=r,opts=opts,ps=ps,q=q);A,routes,F=first_plans(j,M,oq,s,pr.integers(len(ps),size=2))
    assert A==r['A'] and routes==r['routes'] and F['random_pair']==r['fore']['random_pair'];assert F['qnext']==r['fore']['qnext']
    for a,vv in F['forecasts'].items():np.testing.assert_allclose(vv,r['fore']['forecasts'][str(a)],atol=1e-10,rtol=1e-10)
    for ky in ('weights','value','information'):np.testing.assert_allclose(r['fore'][ky],F[ky],atol=1e-10,rtol=1e-10)
    for arm in ARMS:
     a=A[arm];o=second['y'][str(a)];assert mb[5][arm]==o
     if arm=='v411':
      qq=Question(C,oq,o);b=qq.pick(qq.score(head,'full'))
     else:b=routes[arm][symbol(o)]
     assert b==r['B'][arm] and r['lock'][arm]==samekeep(q,oq[1],a,o[1],b,third['y'][str(b)][1]);cost[arm].update(tickets=3,paid_roll=9,paid_steps=p1[q]+p2[a]+p3[b])
    assert A['whole']==A['committed'] and len(set(routes['committed']))==1
    menu=set(range(len(ps))) if r['census'] else {q,*A.values(),*r['B'].values()};assert len(r['held'])==8
    for t,ht in enumerate(r['held'],4):assert set(verify(R,k,r,ht,ps,t,iseal,10**15,'held'))==menu
 return dict(i=i,physical=pc,counts=ct,cost=cost)
if __name__=='__main__':
 out=H/sys.argv[1];head=read(out/'start.json');done=read(out/'exit.json');assert done['complete'] and head['model']==sha(H/'fit1'/'response_profiles.npz') and all(sha(H/f)==h for f,h in head['sha'].items());t=time.monotonic()
 with ProcessPoolExecutor(len(head['ids'])) as ex:rs=list(ex.map(worker,[(i,out,head['mode']=='wire') for i in head['ids']]))
 for a,b in zip(rs,done['workers']):
  assert a['physical']==b['physical'] and a['counts']==b['counts']
  for c in a['cost'].values():assert c['tickets']==3*a['counts']['eligible']
 dump(out/'audit.json',dict(complete=True,by_source=rs,seconds=time.monotonic()-t));print([(x['i'],x['counts']) for x in rs])

