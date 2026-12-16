from exam415 import *
from raw414 import load,verify,steps
from observer415 import observe_verify
from types import SimpleNamespace
TA,TB,TP=np.where((np.arange(8)[:,None,None]!=np.arange(8)[None,:,None])&(np.arange(8)[:,None,None]!=np.arange(8)[None,None,:])&(np.arange(8)[None,:,None]!=np.arange(8)[None,None,:]))
def kvec(q,uq,a,ua,b,ub):
 ts=ua+(a==q)*uq;ns=1+int(a==q)
 if a==b:return np.where(ts+ub>0,a,-1)
 tb=ub+(b==q)*uq;nb=1+int(b==q);return np.where((tb>0)&(tb*ns>ts*nb),b,np.where(ts>0,a,-1))
def rotate(q,uq,ff,U,S):
 a,pre,other,route=ff['a'],ff['pre'],ff['other'],np.array(ff['route']);actual=route[S[:,a]]==other;u=U[TA,a];kk0=kvec(q,uq,a,u,pre,U[TB,pre]);kk1=kvec(q,uq,a,u,other,U[TB,other]);total=U.sum(0)
 def score(k):return (total[k]-U[TA,k]-U[TB,k]-U[TP,k])/5
 v0=score(kk0);v1=score(kk1);delta=v1-v0;full=np.where(actual[TA],v1,v0);sh=np.where(actual[TP],v1,v0);cf=[delta[TA==j].mean() for j in range(8)]
 return dict(rot_actual=float(full.mean()),rot_pre=float(v0.mean()),rot_sham=float(sh.mean()),rot_actual_minus_pre=float((full-v0).mean()),rot_actual_minus_sham=float((full-sh).mean()),rot_abs=float(np.abs(delta).mean()),rot_route_varies=bool(actual.any() and not actual.all()),rot_switch_prob=float(actual.mean()),rot_observed_ranking_reversal=bool(min(cf)<0<max(cf)))
def rewire(i,out,wire):
 md,head=front(i);NN=agents(wire);stats=Counter();phy=Counter();flow={a:Counter() for a in AR};vs={k:Counter() for k in ('book','coin','short','sbook','oldprobe','obook','v414b','v411')};families={k:Counter() for k in ('long','short','oldprobe','legacy')};examples={};roots=[];comparemax=0.
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  w=int(dp.name.split('_')[0]);R,M,cc=load(dp);phy.update(cc)
  for k in 'UT':
   cases=read(dp/(k+'_cases.json'));seal,last=M[k,'endwave414',-1];assert seal[4]==[[r['h'],r['lock']] for r in cases if 'q' in r];pr=rng415(i,k,w,wire,True,217173)
   for r in cases:
    h=r['h'];g=r['g'];b0,ix=R[k,r['first'][0]];rf,ir=R[k,r['first'][1]];assert M[k,'issue_B',h][1]<ix<ir and b0[4:6]==rf[4:6]==[h,-1] and bool(b0[8]&g)!=r['failed'];stats.update(ordinary=1,failed=r['failed']);roots.append(r['rt'])
    for nm in AR:flow[nm]['regular_steps']+=steps(b0)+steps(rf)
    if 'q' not in r:assert (k,'first414',h) not in M;continue
    q=r['q'];ps=programs(r['opts']);m=len(ps);ctx,x=encode(b0[9],g,r['opts'],ps);ct=Context(b0[9],g,r['opts'],*md[k]);assert ct.q==q
    qmk,iq=M[k,'first414',h];amk,ia=M[k,'nominate414',h];bmk,ib=M[k,'respond414',h];kmk,il=M[k,'lock414',h];assert ir<iq<ia<ib<il<last and qmk[4]==q and amk[4:]==[r['A'],r['F'],r['coin']] and bmk[4:]==[r['B'],r['legacy_pair']] and kmk[4]==r['lock']
    p0=verify(R,k,r,r['first_test'],ps,0,iq,ia,'first');p1=verify(R,k,r,r['second'],ps,1,ia,ib,'second');p2=verify(R,k,r,r['third'],ps,2,ib,il,'third');assert set(p0)=={q} and set(p1)==set(r['A'].values()) and set(p2)==set(r['B'].values())
    oq=r['first_test']['y'][str(q)];uq=oq[1];s=ct.first(oq)[0];F,A,zz,law,ww=propose(ctx,x,q,oq,NN,s);coin=int(pr.integers(2));B,ep=third(F,A,zz,law,ww,q,oq,x,r['second']['y'],NN[-1],SimpleNamespace(ct=ct),head,coin)
    assert A==r['A'] and B==r['B'] and ep==r['legacy_pair'] and coin==r['coin']
    for fam in F:
     for field,truth in F[fam].items():
      stored=r['F'][fam][field]
      if field in ('mass','gap','information','value'):
       error=float(np.max(np.abs(np.asarray(stored)-truth)));comparemax=max(comparemax,error);assert error<2e-6
      else:assert stored==truth
    choices={v for ff in F.values() for v in (ff['pre'],ff['other'])}|set(ep);miss=choices-set(B.values());thirds=dict(r['third']['y']);ex=r['observer']
    if miss:
     assert observe_verify(R,k,r,ex,ps,last)==miss;thirds.update(ex['y'])
    else:assert ex is None
    stats.update(eligible=1,extra_observer_programs=len(miss))
    menu=choices|{q,*A.values(),*B.values()};U=np.zeros((8,m+1));GG=U.copy();S=np.zeros((8,m+1),int)
    for t,hh in enumerate(r['held']):
     assert set(verify(R,k,r,hh,ps,4+t,last,10**15,'held'))==menu
     for j in menu:
      outc=hh['y'][str(j)];U[t,j]=outc[1];GG[t,j]=outc[2];S[t,j]=symbol(outc)
    assert len(r['held'])==8;avg=U.mean(0);goal=GG.mean(0);vals={};locks={}
    for arm in AR:
     a=A[arm];b=B[arm];ua=r['second']['y'][str(a)][1];ub=thirds[str(b)][1];kept=int(samekeep(q,uq,a,ua,b,ub));assert kept==r['lock'][arm];val=float(avg[kept]);vals[arm]=val;locks[arm]=kept
     flow[arm].update(n=1,tickets=3,paid_steps=p0[q]+p1[a]+p2[b],net=val,goal=float(goal[kept]),good=val>0,bad=val<0,kept=kept>=0,compound=kept>=6)
    for nm in vs:
     dx=vals['read']-vals[nm];vs[nm].update(delta=dx,better=dx>0,worse=dx<0,tie=dx==0,changed_test=B['read']!=B[nm],changed_keep=locks['read']!=locks[nm])
    for fam in families:
     if fam=='legacy':a=A['v414b'];pre,other=ep;chosen=B['v414b']
     else:
      ff=F[fam];a,pre,other=ff['a'],ff['pre'],ff['other'];chosen=B[{'long':'read','short':'short','oldprobe':'oldprobe'}[fam]]
     obs=r['second']['y'][str(a)];o=symbol(obs);ua=obs[1];up=thirds[str(pre)][1];un=thirds[str(other)][1];kp=samekeep(q,uq,a,ua,pre,up);kn=samekeep(q,uq,a,ua,other,un);d=float(avg[kn]-avg[kp]);switch=chosen!=pre;v=d if switch else 0.;better=d>0 if switch else d<0;worse=d<0 if switch else d>0;c=families[fam]
     c.update(n=1,distinct=pre!=other,switch=switch,disagree_keep=kp!=kn,informative=d!=0,rival_better=d>0,plan_better=d<0,picked_better=better,picked_worse=worse,available_gain=max(0,d),mean_abs_delta=abs(d),realized=v,switch_changes_keep=switch and kp!=kn,switch_better=v>0,switch_worse=v<0,neutral3=up==un==0,same_original=kp==kn==-1)
     if fam!='legacy':
      prr=np.asarray(ff['mass']);gap=np.asarray(ff['gap']);pred=float(gap[o]);before=float(prr@gap)
      c.update(expected=ff['information'],sqerr_after=(pred-d)**2,sqerr_before=(before-d)**2,receipt_nll=-np.log(prr[o]),pred_recourse_positive=ff['information']>1e-9);c.update(rotate(q,uq,ff,U,S))
     if fam=='long' and d!=0:
      label=('switch' if switch else 'stay')+('_correct' if better else '_wrong')
      if label not in examples:
       asrules=lambda j:[r['opts'][t] for t in ps[j]] if j>=0 else []
       examples[label]=dict(i=i,w=w,track=k,h=h,rt=r['rt'],A=asrules(a),pre=asrules(pre),rival=asrules(other),actual_A=obs,branch_utility_gaps={str(j):round(float(gap[j]),6) for j in range(16)},observed_symbol=o,foreseen_before=before,foreseen_after=pred,switch=bool(switch),paid_pre=thirds[str(pre)],paid_rival=thirds[str(other)],pre_kept=asrules(kp),rival_kept=asrules(kn),future_pre=avg[kp],future_rival=avg[kn])
 return dict(i=i,counts=stats,physical=phy,flow=flow,comparisons=vs,families=families,examples=examples,root_count=len(roots),rt=roots,replay_max=comparemax)
def worker(arg):return rewire(*arg)
if __name__=='__main__':
 out=ROOT/sys.argv[1];h=read(out/'start.json');end=read(out/'exit.json');wire=h['wire'];fitpath=ROOT/('wire_fit' if wire else 'fit1')
 assert end['complete'] and all(sha(ROOT/k)==v for k,v in h['sources'].items()) and sha(fitpath/'exit.json')==h['fit']
 with ProcessPoolExecutor(len(h['ids'])) as ex:rs=list(ex.map(worker,[(i,out,wire) for i in h['ids']]))
 G={k:Counter() for k in ('counts','physical')};obj={k:{j:Counter() for j in rs[0][k]} for k in ('flow','comparisons','families')};examples={};roots=set();training=set()
 for folder in (OLD/'data_new',OLD/'data_old',ROOT/('wire_practice' if wire else 'practice1')):
  for f in folder.glob('*.npz'):
   with np.load(f) as dat:training.update(dat['ids'].tolist())
 for r,rr in zip(rs,end['workers']):
  assert {k:v for k,v in r['counts'].items() if k!='extra_observer_programs'}==rr['counts'] and r['physical']==rr['physical'],(r['counts'],rr['counts'],r['physical'],rr['physical']);ids=r.pop('rt');assert not set(ids)&training;roots.update(ids)
  for k in G:G[k].update(r[k])
  for k,d in obj.items():
   for j in d:d[j].update(r[k][j])
  for name,x in r['examples'].items():examples.setdefault(name,x)
 for nm,d in obj['flow'].items():assert d['tickets']==G['counts']['eligible']*3
 assert abs(obj['families']['long']['realized']-obj['comparisons']['book']['delta'])<1e-9
 dump(out/'audit.json',dict(complete=True,analyses={s:sha(ROOT/s) for s in ('audit415.py','observer415.py','RECEIPT_TEST.md')},**G,**obj,examples=examples,distinct_starts=len(roots),by_source=rs,validation_reused_in_exam=0));print('native complete',G['counts'],[(a,b['net']) for a,b in obj['flow'].items()])

