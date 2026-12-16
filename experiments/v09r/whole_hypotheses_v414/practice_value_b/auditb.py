from baseb import *
from raw414 import load,verify,steps
def src(v):
 i,out,wire=v;M=Actor(H/'fit1'/'response_profiles.npz');bt=np.load(P/'fit1'/'credit.npy');md,head=front(i);stats=Counter();cost={a:Counter() for a in AR};phys=Counter();C=Counter();split=Counter();lessons=Counter();X=set()
 for name in ('data_old','data_new'):
  for p in (H/name).glob('*.npz'):
   with np.load(p) as d:X.update(map(int,d['ids']))
 for p in (H/'blind1'/'capture').glob('*/*_blind/*_cases.json'):X.update(r['rt'] for r in read(p))
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  w=int(dp.name.split('_')[0]);R,m,pc=load(dp);phys.update(pc)
  for k in 'UT':
   cases=read(dp/(k+'_cases.json'));seal,ilast=m[k,'endwave414',-1];assert seal[4]==[[r['h'],r['lock']] for r in cases if 'q' in r];pr=np.random.default_rng(seed(i,k,w,wire,'blind',247707))
   for r in cases:
    h=r['h'];g=r['g'];assert r['rt'] not in X;ba,ix=R[k,r['first'][0]];rf,ir=R[k,r['first'][1]];assert m[k,'issue_B',h][1]<ix<ir and ba[4:6]==rf[4:6]==[h,-1] and bool(ba[8]&g)!=r['failed'];stats.update(ordinary=1,failed=r['failed'])
    for a in AR:cost[a].update(regular_steps=steps(ba)+steps(rf))
    if 'q' not in r:assert (k,'first414',h) not in m;continue
    stats['eligible']+=1;q=r['q'];op=r['opts'];ps=programs(op);old=Context(ba[9],g,op,*md[k]);assert old.q==q
    mq,iq=m[k,'first414',h];ms,ia=m[k,'nominate414',h];mb,ib=m[k,'respond414',h];mk,ik=m[k,'lock414',h];assert ir<iq<ia<ib<ik<ilast and mq[4]==q and ms[4:]==[r['A'],r['pre'],r['routes'],r['coin']] and mb[4:]==[r['B'],*r['pred']] and mk[4]==r['lock']
    p0=verify(R,k,r,r['first_test'],ps,0,iq,ia,'first');p1=verify(R,k,r,r['second'],ps,1,ia,ib,'second');p2=verify(R,k,r,r['third'],ps,2,ib,ik,'third');assert set(p0)=={q} and set(p1)==set(r['A'].values()) and set(p2)==set(r['B'].values())
    o=r['first_test']['y'][str(q)];s=old.first(o)[0];ctx,x=encode(ba[9],g,op,ps);pi,law=M.law(ctx,x);wg=observe(pi,law,q,symbol(o));Z=plan(law,wg,q,o[1]);a=Z['a'];oa=r['second']['y'][str(a)];direct,raw,fix,gen,cal=choose(bt,x,law,wg,Z,a,q,o[1],symbol(oa));np.testing.assert_allclose(r['pred'],[gen,cal],atol=1e-10,rtol=1e-9)
    assert r['A']=={v:s if v=='v411' else a for v in AR} and r['coin']==int(pr.integers(2)) and Z['branch'][a].tolist()==r['routes'] and r['pre']==fix
    v=Question(old,o,r['second']['y'][str(s)]);assert r['B']==dict(direct=direct,model=raw,fixed=fix,coin=raw if r['coin'] else fix,v411=v.pick(v.score(head,'full')))
    js={q,*r['A'].values(),*r['B'].values()};U=np.zeros((8,len(ps)+1));GG=U.copy()
    for i0,ht in enumerate(r['held']):
     assert set(verify(R,k,r,ht,ps,4+i0,ilast,10**15,'held'))==js
     for j in js:U[i0,j]=ht['y'][str(j)][1];GG[i0,j]=ht['y'][str(j)][2]
    assert len(r['held'])==8;su=U.sum(0);vv=U.mean(0);vals={}
    for arm in AR:
     a0=r['A'][arm];b=r['B'][arm];u=r['second']['y'][str(a0)][1];uu=r['third']['y'][str(b)][1];j=samekeep(q,o[1],a0,u,b,uu);assert j==r['lock'][arm];val=float(vv[j]);vals[arm]=val;rot=0.
     for t in range(8):
      kk=samekeep(q,o[1],a0,u,b,U[t,b]);rot+=(su[kk]-U[t,kk])/56
     cost[arm].update(n=1,tickets=3,paid_steps=p0[q]+p1[a0]+p2[b],net=val,goal=float(GG[:,j].mean()),good=val>0,bad=val<0,rotated=float(rot))
    for other in ('model','fixed','coin','v411'):
     dx=vals['direct']-vals[other];split.update({other+'_gain':dx,other+'_win':dx>0,other+'_loss':dx<0,other+'_changed_whole':r['lock']['direct']!=r['lock'][other]})
    if raw!=fix:
     tag='back_to_repeat' if raw==a else 'leave_repeat' if fix==a else 'switch_other';C.update(disagree=1,picked_model=direct==raw,picked_fixed=direct==fix,informative=vals['model']!=vals['fixed'],raw_gain=vals['model']-vals['fixed'],picked_the_better=vals['model']!=vals['fixed'] and vals['direct']==max(vals['model'],vals['fixed']))
     lessons.update({tag+'_n':1,tag+'_direct_picked_model':direct==raw,tag+'_raw_minus_fixed':vals['model']-vals['fixed'],tag+'_direct_minus_fixed':vals['direct']-vals['fixed']})
 return dict(i=i,counts=stats,physical=phys,flow=cost,vs=split,choice=C,modes=lessons)
if __name__=='__main__':
 out=P/sys.argv[1];head=read(out/'start.json');done=read(out/'exit.json');assert done['complete'] and all(sha(P/k)==v for k,v in head['sources'].items()) and head['head']==sha(P/'fit1'/'credit.npy') and head['base']==sha(H/'fit1'/'response_profiles.npz')
 with ProcessPoolExecutor(len(head['ids'])) as ex:rs=list(ex.map(src,[(i,out,head['wire']) for i in head['ids']]))
 total=Counter();flow={a:Counter() for a in AR};vs=Counter();choice=Counter();mc=Counter()
 for a,b in zip(rs,done['workers']):
  assert a['counts']==b['counts'] and a['physical']==b['physical'];total.update(a['counts']);vs.update(a['vs']);choice.update(a['choice']);mc.update(a['modes'])
  for arm in AR:assert a['flow'][arm]['tickets']==3*a['counts']['eligible'];flow[arm].update(a['flow'][arm])
 dump(out/'audit_and_metrics.json',dict(complete=True,counts=total,flow=flow,vs=vs,choice=choice,modes=mc,by_source=rs));print(total,choice,{a:flow[a]['net']/total['eligible'] for a in AR})

