"""Live task → old dispute screen → two zero receipts → prediction before a new paired intervention → decision → 32 withheld interventions."""
from base433 import *
import learn433 as learn
from types import SimpleNamespace
WINS=40
ROOT=HERE/'live1'
def paid(j,t,choices):
 b,ref=original(j,t);E,r,ep=j.E,j.r,j.ep;h,bn,g=r['h'],r['bn'],r['g'];changes=[];res=[]
 for tar in choices:
  rules=[j.opts[a] for a in j.ps[tar]]
  if len(rules)==1:v=ev.xrun(E,h,t,ep,bn,*rules[0])
  else:v,_=combined(E,h,t,ep,bn,rules)
  changes.append(v);gg,c=splitutility(b['bit'],ref['bit'],v['bit'],g);res.append([int(gg-c),int(gg),int(c)])
 return [b['sid'],ref['sid'],{str(a):v['sid'] for a,v in zip(choices,changes)}],res,b['bit'],changes
def ledger(r,pair):
 out=np.zeros((2,2),int)
 for stage in ('one','two','three','common19','t4','t5'):
  for j,(_,net,*_) in r[stage]['y'].items():
   if int(j) in pair:out[pair.index(int(j))]+=[1,int(net)]
 out[0,0]+=2
 return out
def ordinary(counts,z):
 nn=np.asarray(counts,int)+np.column_stack((np.ones(2,int),z));return int(np.argmax(np.r_[0,nn[:,1]/nn[:,0]]))
def before(i,st,models0,w,k,panels,fd):
 N,M,C,R,W,eq,rf,mi=models0;B=eq[0];fd.mkdir();eligible=[];nums=Counter()
 with gzip.open(fd/'prefix.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  mark=lambda name,*a:obs_marker(f,name,*a)
  rows,cs,boards,n,gr=common19(st,panels,k,i,w,False,'blind',f,N,M);nums.update(n)
  pp={u:p for u,p in public_batch(cs,gr,M,C,R,W,B).items() if not cs[u]['inc']};marks={};screen={}
  mark('pre4',{u:p['J'] for u,p in pp.items()})
  for u,p in pp.items():
   d=cs[u];j=d['job'];tar=d['tar'][p['J']];j.E.stage='prefix4_433';t=actual(j,4,[tar]);rows[u]['t4']=t;k4=token(t,tar);marks[u]=initial424(eq,p,k4,process(t,tar),0)
  mark('pre5',{u:v['q'] for u,v in marks.items()})
  for u,p in pp.items():
   d=cs[u];j=d['job'];v=marks[u];q=int(v['q']);ix=p['s'] if not q else 1-p['s'];pair=[int(d['tar'][ix]),int(d['tar'][1-ix])];j.E.stage='prefix5_433';t=actual(j,5,[pair[0]]);rows[u]['t5']=t;ks=token(t,pair[0]);br=disposition(v,ks,process(t,pair[0]),B);sv=choose_stratum(br,public_coin(i,w,k,u));nums.update(dispute=int(br['primary']),agree=int(br['agree']))
   if sv:screen[u]=(int(sv),pair,q)
  mark('pre_two_ties',screen);nums.update(screen4=len(pp),stratum1=sum(s[0]==1 for s in screen.values()),stratum2=sum(s[0]==2 for s in screen.values()))
  for u,(sv,pair,q) in screen.items():
   d=cs[u];j=d['job'];r=rows[u];obs=[]
   for tn in (6,7):
    j.E.stage=f'tie{tn}_433';raw,ret,base,chg=paid(j,tn,[pair[0]]);obs.append([int(base),int(chg[0]['bit']),ret[0][0]]);r[f't{tn}']=raw
   mark('two_real_receipts',u,obs)
   if any(t[-1]!=0 for t in obs):continue
   x=learn.feat(emb1(B,d),r['g'],q,*obs[0][:2],*obs[1][:2]);j2=SimpleNamespace(E=j.E,ep=j.ep,opts=j.opts,ps=j.ps,r={'h':r['h'],'g':r['g'],'bn':r['bn']});entry=dict(u=u,root=r['rt'],sv=sv,g=r['g'],q=q,pair=pair,x=x.tolist(),two=obs,counts=ledger(r,pair).tolist(),random_j=public_coin(i,w,k,u,4335)%24)
   eligible.append((entry,j2));nums.update(double1=int(sv==1),double2=int(sv==2))
  mark('screen_end',[e['u'] for e,_ in eligible]);dump(fd/'prefix.json',dict(rows=rows,funded=gr,screen=screen,eligible=[e for e,_ in eligible]))
 pref=Counter()
 for bd in boards:
  pref.update(bd.ct)
  # All prior receipts are in the immutable log; later tapes use distinct numbers, never re-execute a prefix.
  bd.visible.clear();bd.cache.clear();bd.re.clear();bd.ro.clear()
 return eligible,nums,pref
def finish(fd,active,net,ck):
 locked={};runs={};phys=Counter();boards={id(j.E):j.E for e,j in active};init={id(v):v.ct.copy() for v in boards.values()}
 with gzip.open(fd/'future.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for bd in boards.values():bd.f=Lane(f,bd.pan)
  def mark(name,*args):obs_marker(f,name,*args)
  mark('sealed_weights',ck)
  # All decisions for all possible readings written before either complete intervention, not only before the evaluation.
  for e,j in active:
   u=e['u'];pl=net.plan(np.asarray(e['x'],'f4'),e['random_j']);mark('contingent_prediction',u,pl);runs[u]=dict(plan=pl)
  for e,j in active:
   u=e['u'];pl=runs[u]['plan'];j.E.stage='paired8_433';raw,ret,_,vv=paid(j,8,e['pair']);dz=[v[0] for v in ret];z=5*(dz[0]+2)+(dz[1]+2)
   obs={s:one(vv[0]['tr'],vv[0]['sub'],vv[1]['tr'],vv[1]['sub'],view['j']) for s,view in pl['views'].items()};acts=dict(masked=pl['actions0'][z],ordinary=ordinary(e['counts'],dz));ps=dict(masked=pl['h0'][z])
   for s,v in pl['views'].items():m=obs[s]['event'];acts[s]=v['actions'][z][m];ps[s]=v['h'][z][m]
   locked[u]=dict(actions=acts,belief=ps);mark('paired_read',u,raw,dz,obs);runs[u].update(raw=raw,deltas=dz,obs=obs);del runs[u]['plan']
  mark('lock_before_evaluation',locked);f.flush()
  for e,j in active:
   u=e['u'];j.E.stage='unseen_433';runs[u]['held']=[paid(j,t,e['pair'])[0] for t in range(24,56)]
  mark('end',len(active))
 dump(fd/'observation.json',dict(locked=locked,runs=runs))
 for bd in boards.values():phys.update(bd.ct-init[id(bd)])
 return phys
def worker(i):
 tm=time.monotonic();st=world(i,ROOT);mm=models();queue=[];ct=Counter();pr=Counter();po=Counter()
 for w in range(WINS):
  panels=panels19(st,w,'blind')
  for k in 'UT':
   fd=ROOT/'capture'/str(i)/f'window_{w}_{k}';ac,counts,pf=before(i,st,mm,w,k,panels,fd);ct.update(counts);pr.update(pf);queue.append((fd,ac))
 dump(ROOT/f'prefix_{i}.json',dict(i=i,counts=ct,physical=pr,seconds=time.monotonic()-tm))
 # No dependent test or verification tape is requested until the selected training artifact exists.
 while not (HERE/'fit'/'done.json').exists():time.sleep(3)
 fit=learn.read(HERE/'fit'/'done.json');sel=fit['selected'];assert fit['complete'] and sha(HERE/'fit'/sel['file'])==sel['sha'];net=learn.Deploy(HERE/'fit'/sel['file']);ts=time.monotonic()
 for fd,ac in queue:po.update(finish(fd,ac,net,sel['sha']))
 res=dict(i=i,counts=ct,prefix=pr,paired_and_held=po,post_seconds=time.monotonic()-ts,elapsed=time.monotonic()-tm,weights=sel['sha']);dump(ROOT/f'exit_{i}.json',res);return res
if __name__=='__main__':
 begin(ROOT);dump(ROOT/'start.json',dict(seed=43327183,start=962143300000,workers=8,windows=WINS,session='new prospective field',model_still_training=not (HERE/'fit'/'done.json').exists(),code={n:sha(HERE/n) for n in ('native433.py','learn433.py','base433.py','PROTOCOL.md','math.md')},training_start=sha(HERE/'fit'/'start.json')));tm=time.monotonic()
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(worker,range(8)))
 dump(ROOT/'exit.json',dict(complete=True,workers=rs,seconds=time.monotonic()-tm));print([r['counts'] for r in rs])
