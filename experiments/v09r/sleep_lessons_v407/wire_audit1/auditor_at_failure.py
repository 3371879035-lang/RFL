"""Independent read-only reconstruction of follow-up outcomes, cue, prediction loss, costs and chronology.
No environment calls, training-data generation, or rewriting earlier results."""
from pathlib import Path
import sys,json,gzip,pickle,hashlib,os,time
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[v]='1'
import numpy as np
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
BASE=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=1)
def uc(bit,ref,goal):
 if ref&(~bit):return -1
 return int((bit&(~ref)&goal)!=0)
def reconstruct(b,r,e,x,g):
 assert b[2]=='episode' and r[2]=='ref' and e[2]=='edit' and b[4:6]==r[4:6]==e[4:6] and b[6]==e[6] and x==e[7:10]
 t,a,targ=x;old=b[9];new=e[12];trigger=t<len(b[10]) and b[10][t]==a
 assert bool(e[10])==trigger
 if trigger:
  visible=lambda tr:[s[0][1:9] for s in tr[t+1:t+4]]
  delivered=lambda tr:[s[2] for s in tr[t:t+3]]
  c=3 if visible(old)!=visible(new) else 2 if delivered(old)!=delivered(new) else 1
 else:c=0
 rb=r[6][7];return [c,uc(e[11],rb,g)-uc(b[8],rb,g),int(bool(e[11]&g))-int(bool(b[8]&g))]
def nsteps(a):return len(a[6][8]) if a[2]=='ref' else len(a[9]) if a[2]=='episode' else len(a[12])
def loss(p,y):return sum(sum((p[i]-(i==a))**2 for i in range(4)) for a in y)/len(y)
def equal(x,y):assert np.allclose(x,y,atol=3e-12,rtol=1e-11),(x,y)
def metrics(r,grp):
 s=r['students'][str(grp)];t=[f['y'][str(s['nom'])] for f in r['future']];keep=s['keep'];delta=sum(v[1] for v in t)/3 if keep else 0.
 uavg=sum(f['base'][1] for f in r['future'])/3
 gbase=sum(f['base'][0] for f in r['future'])/3
 gdiff=sum(v[2] for v in t)/3 if keep else 0.
 best=max([0]+[sum(f['y'][str(q)][1] for f in r['future'])/3 for q in range(4)])
 return dict(pre=s['before_loss'],post=s['loss'],improve=s['before_loss']-s['loss'],keep=int(keep),gain=delta,goal_gain=gdiff,
  utility=uavg+delta,goal=gbase+gdiff,help=int(delta>0),harm=int(delta<0),flat_keep=int(keep and delta==0),miss=int(not keep and best>0),
  room=best-delta,action_revised=int(s['nom']!=s['without']),belief_move=abs(s['w']-.5),probe_cost=s['online_steps'])
def roleadd(store,role,m):
 a=store[role];a['n']+=1
 for q,v in m.items():a[q]+=v
def participant(args):
 out,i,wd=args;root=out/'capture'/str(i);md=out/'models'/str(i);origin=BASE.parent/'practice_proposal_v406'/'target1'/'capture'/str(i)
 hashes=j(md/'origin_hashes.json');assert all(sha(origin/f)==h for f,h in hashes.items())
 used=j(md/'exit.json');sums=defaultdict(Counter);comp=defaultdict(Counter);collect=Counter();masks=Counter();stage_sums={};teacher_d={};last={};sets={k:set() for k in 'UT'};outside={k:set() for k in 'UT'}
 for f in hashes:
  if 'cases.json' in f:
   k=f.split('/')[-1][0];outside[k].update(a['rt'] for a in j(origin/f))
 pairings=defaultdict(list);wdiag=[];exp=Counter();chains=hashlib.sha256();extras=Counter();simcnt=Counter()
 for phase in ('practice','blind'):
  phasecost=Counter()
  for w in range(used['counts'][phase]['waves']):
   d=root/f'{w:03}_{phase}';cp=j(d/'issued_courses.json');trn=phase=='practice';take=Counter()
   raw={k:{} for k in 'UT'};mks={k:defaultdict(dict) for k in 'UT'};native=d/'native.jsonl.gz';chains.update(sha(native).encode())
   with gzip.open(native,'rt',encoding='utf8') as f:
    for ix,line in enumerate(f):
     a=json.loads(line);k,stage,what=a[:3]
     if what in ('ref','edit','episode'):
      sid=a[3];assert sid not in raw[k];raw[k][sid]=(a,ix);take['episodes']+=1;take['steps']+=nsteps(a)
      if what=='edit':take['conditional_edits']+=1
      if what=='ref':take['refs']+=1
     elif what in ('issue_B','issue_diagnostic','issue_whole','lock'):
      assert what not in mks[k][a[3]];mks[k][a[3]][what]=(a,ix)
   assert take==Counter(j(d/'usage407.json')['physical']);phasecost.update(take)
   for k in 'UT':
    co=cp[k];X=np.asarray(co['features']);dim=X.shape[1];dflt=teacher_d.setdefault(k,[8*np.eye(dim),np.zeros(dim),0]);A,b,n=dflt
    wx=np.linalg.solve(A,b);equal(X@wx,co['forecast']);assert n==co['teacher_count']
    assert len(co['roots'])==len(set(co['roots']))==16
    for pm in co['permutations']:assert sorted(pm)==list(range(16))
    cf=Counter();values=[];vec=[];by=[];learn=int(np.argmax(co['forecast']))+2;ext=d/(k+'_cases.json');chains.update(sha(ext).encode())
    for r in j(ext):
     h=r['h'];g=r['g'];rt=r['root'];assert rt not in sets[k] and rt not in outside[k];sets[k].add(rt)
     first,rf=[raw[k][int(v)] for v in r['first']];iv=mks[k][h];assert first[0][4:6]==[h,-1] and rf[0][4:6]==[h,-1];assert r['failed']==(not bool(first[0][8]&g));assert iv['issue_B'][1]<first[1]
     if not trn:collect['roots']+=1;collect['failed']+=r['failed']
     if 'students' not in r:assert len(iv)==1;continue
     opt=r['opts'];assert len(set(map(tuple,opt)))==5 and all(first[0][10][x[0]]==x[1] and x[1]!=x[2] for x in opt)
     if not trn:collect['eligible']+=1
     rand=r['arms']['random'];assert r['arms']['plain']==1 and rand in range(2,8);issued,ip=iv['issue_diagnostic'];ni=iv['issue_whole'][1];li=iv['lock'][1]
     assert ip>first[1] and ip>rf[1] and issued[4]==opt
     def get(trip,ta):
      bi,ri,es=trip;b=braw=raw[k][bi];ref=raw[k][ri];assert b[0][4:6]==ref[0][4:6]==[h,ta];yy={};stp={};ordinal=[]
      for qq,v in es.items():
       e,ord0=raw[k][v];yy[qq]=reconstruct(b[0],ref[0],e,opt[int(qq)],g);ordinal.append(ord0);stp[qq]=nsteps(e)+nsteps(b[0])+nsteps(ref[0])
      return yy,stp,ordinal+[b[1],ref[1]],[int(bool(b[0][8]&g)),uc(b[0][8],ref[0][6][7],g)]
     obs,steps,porder,_=get(r['probe'],0);assert obs==r['observed'] and min(porder)>ip and max(porder)<ni
     confirm,csteps,order,_=get(r['confirm'],1);assert confirm==r['confirmed'] and min(order)>ni and max(order)<li
     truth=[]
     for off,fut in enumerate(r['future']):
      y,_,order,base=get(fut['ids'],2+off);assert min(order)>li and y==fut['y'] and fut['base']==base and '4' in y;truth.append(y['4'][0])
      if not trn:assert set(y)==set('01234');masks[str(y['4'][0])]+=1
     pp=r['students'];assert set(pp)==({str(rand),'1'} if trn else set('01234567'))
     for n2,s in pp.items():
      q=str(s['q']);nm=str(s['nom']);assert q!='4' and nm!='4' and s['q']==issued[6][n2]
      equal(s['pre'],issued[7][n2]);assert s['nom']==iv['issue_whole'][0][4][n2][0];equal(s['post'],iv['issue_whole'][0][4][n2][1])
      assert s['keep']==(confirm[nm][1]>0)==iv['lock'][0][4][n2];equal(sum(s['post']),1);equal(sum(s['pre']),1);equal(s['w'],s['hyp'][0]/sum(s['hyp']))
      equal(loss(s['pre'],truth),s['before_loss']);equal(loss(s['post'],truth),s['loss']);s['online_steps']=steps[q]+csteps[nm]
     z=pp['1']['loss']-pp[str(rand)]['loss'];values.append(z);vec.append(X[rand-2])
     if trn:
      exp['assignments']+=1;exp['positive']+=z>1e-12;exp['negative']+=z< -1e-12;exp['zero']+=abs(z)<=1e-12
      continue
     assert r['arms']['learned']==learn and r['arms']['rule']==int(np.argmax(co['heuristic']))+2
     by.append([pp[str(z)]['loss'] for z in range(2,8)])
     for role,val in r['arms'].items():roleadd(sums,role,metrics(r,val));roleadd(sums,k+':'+role,metrics(r,val))
     for other in ('plain','random','rule','none'):
      sn=pp[str(learn)];so=pp[str(r['arms'][other])];dst=comp[other];m=metrics(r,learn);mo=metrics(r,r['arms'][other])
      ds=so['loss']-sn['loss'];dg=m['gain']-mo['gain'];dst['n']+=1;dst['brier_gain']+=ds;dst['utility_gain']+=dg
      for key,var in [('B',ds),('U',dg)]:dst[key+('win' if var>1e-12 else 'loss' if var< -1e-12 else 'tie')]+=1
      for key in ('q','nom','keep'):dst['different_'+key]+=so[key]!=sn[key]
      dst['different_applied']+=(sn['nom'] if sn['keep'] else -1)!=(so['nom'] if so['keep'] else -1)
     extras['nom_could_help_but_rejected']+=int(not pp[str(learn)]['keep'] and sum(f['y'][str(pp[str(learn)]['nom'])][1] for f in r['future'])>0)
    if trn and values:
     xx=np.stack(vec);dflt[0]+=xx.T@xx;dflt[1]+=xx.T@np.asarray(values);dflt[2]+=len(values)
    if not trn and by:
     vv=np.mean(by,axis=0);wdiag.append(dict(k=k,w=w,n=len(by),score=co['forecast'],post=vv.tolist(),choice=learn-2,random_spread=float(vv.max()-vv.min()),learn_regret=float(vv[learn-2]-vv.min()),mean_minus_learn=float(vv.mean()-vv[learn-2]),learn_score=float(co['forecast'][learn-2]),rank_better=int(np.sum(vv<vv[learn-2]-1e-12))))
  assert dict(phasecost)==dict(used['native'][phase]);stage_sums[phase]=phasecost
 with (md/'final.pkl').open('rb') as f:sealed=pickle.load(f)
 for k,(A,b,n) in teacher_d.items():equal(A,sealed[k].A);equal(b,sealed[k].B);equal(np.linalg.solve(A,b),sealed[k].w);assert n==sealed[k].n
 return dict(source=i,counts=collect,role=sums,compare=comp,teaching=exp,windows=wdiag,events=masks,native=stage_sums,extras=extras,receipt_digest=chains.hexdigest())
def main():
 out=BASE/sys.argv[1];dst=BASE/sys.argv[2];dst.mkdir();rr=j(out/'exit.json');assert rr['complete'];st=j(out/'start.json');files=st['files']
 for n,h in files.items():assert sha((BASE if (BASE/n).exists() else BASE.parent/'practice_proposal_v406')/n)==h
 ids=st['sources']
 with ProcessPoolExecutor(min(8,len(ids))) as ex:R=list(ex.map(participant,[(out,i,dst) for i in ids]))
 role=defaultdict(Counter);comp=defaultdict(Counter);events=Counter();ct=Counter();educ=Counter();nat=defaultdict(Counter);screen=defaultdict(Counter);diagn=[]
 for a,w in zip(R,rr['workers']):
  for k,v in a['role'].items():role[k].update(v)
  for k,v in a['compare'].items():comp[k].update(v)
  for k,v in a['native'].items():nat[k].update(v)
  for k,v in w['screen'].items():screen[k].update(v)
  events.update(a['events']);ct.update(a['counts']);educ.update(a['teaching']);diagn.extend(a['windows'])
 def standard(c):return {k:v/c['n'] for k,v in c.items() if k!='n'}
 source=[dict(i=a['source'],n=a['counts']['eligible'],teach=a['teaching']['assignments'],sec=w['teaching_seconds'],
  practice_waves=w['counts']['practice']['waves'],blind_waves=w['counts']['blind']['waves'],
  B={k:v['brier_gain']/v['n'] for k,v in a['compare'].items()},U={k:v['utility_gain']/v['n'] for k,v in a['compare'].items()}) for a,w in zip(R,rr['workers'])]
 ws=np.array([v['n'] for v in diagn]);wd={k:float(np.average([z[k] for z in diagn],weights=ws)) for k in ('random_spread','learn_regret','mean_minus_learn','rank_better','learn_score')}
 summary=dict(scope='fixed simulator, native self practice; not treatment of general RFL',blind=ct,teaching=educ,events=events,role_sums=role,role_means={k:standard(v) for k,v in role.items()},comparisons=comp,course_diagnostics=wd,sources=source,native=nat,upstream=screen,wall=rr['wall'])
 write(dst/'summary.json',summary);write(dst/'audit_by_source.json',R);print(json.dumps({k:summary[k] for k in ['blind','teaching','comparisons','course_diagnostics']},ensure_ascii=False))
if __name__=='__main__':main()

