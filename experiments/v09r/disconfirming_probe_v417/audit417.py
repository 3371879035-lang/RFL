"""Replay public grants and verify every new receipt against stored native steps. Does not call the simulator."""
from exam417 import *
from extract417 import basecheck,verify_trip,steps
from audit416 import frames
from actor417 import posterior
def worker(args):
 i,out,wire=args;N=base_net();parent=TestValue(selected416(False));model=ProbeNet(weights(wire));md,_=front(i);ct=Counter();phys=Counter();items=[];ids_all=set();bill=Counter();nativecost=Counter();ns=4 if wire else 8
 for w in range(1 if wire else 12):
  for k in 'UT':
   dp=out/'capture'/str(i)/f'window_{w}_{k}';R,M,admin,pc=frames(dp,k);phys.update(pc);events=iter(admin);dat=read(dp/'records.json');rows=dat['rows'];rd=dat['tours'];held=dat['holds'];proof={};status={};bills={};basis={};known=set();paid=0;expected=[];reg=Registry(parent,4178759+915131*i+130049*w+1879*(k=='T'));state=dict(cards={},assigned=[],locks={},packet=None)
   def pop(tag,*prefix):
    ix,ev=next(events);assert ev[:len(prefix)+1]==[tag,*prefix],(dp.name,tag,prefix,ev[:len(prefix)+1]);return ix,ev[len(prefix)+1:]
   def same(a,b):
    # Exact restart should preserve route/observed history; tiny numerical printing differences can only affect recorded floating predictions.
    if isinstance(a,dict):assert a.keys()==b.keys();[same(v,b[n]) for n,v in a.items()]
    elif isinstance(a,list):assert len(a)==len(b);[same(x,y) for x,y in zip(a,b)]
    elif type(a) is float:assert abs(a-b)<1e-6*(1+abs(a)),(a,b)
    else:assert a==b,(a,b)
   for half in (0,1):
    wave=2*w+half;d=out/'capture'/str(i)/f'{wave:03d}_blind'
    with np.load(d/'public_before.npz') as p:
     starts=rand(i,k,wave,wire,True).permutation(np.flatnonzero(p[k+'_reach']))[:4*ns]
     for j in range(4):expected.append([(f'{wave}:{int(h)}',int(p[k+'_ids'][h])) for h in starts[ns*j:ns*(j+1)]])
   def trial(group,b,slot,u,arm,why,t,p):
    args=(group,b,slot,u,arm,why,t,p);ig,v=pop('issue',*args);assert not v;ir,(reuse,visible)=pop('receive',*args);key=f'{t}:{p}';assert reuse==((u,key) in known)
    wave=int(u.split(':')[0]);z=rd[u][key];ps,_,_,lo,_=basis[u];cost=verify_trip(R[wave],k,rows[u],z,ps,t,lo,ir,'trial');assert set(cost)=={p}
    raw,ia=R[wave][k,z['ids'][2][str(p)]];assert (ia<ig if reuse else ig<ia<ir);known.add((u,key))
    y=rec(z,p);s=entry(z,p,'event');assert visible==dict(y=y,event=s);bo=bills[u].setdefault(arm,dict(steps=0,tickets=0));bo['tickets']+=1;bo['steps']+=cost[p];return visible
   def openpacket(u,b,slot,g):
    cd=state['cards'][u];sd=slot_seed(i,k,w,b,slot,g=='supported');ix,(record,)=pop('predictions',g,b,slot,u,sd);ps=make_plans(cd,model,parent,sd,b==7);same(ps,record);hist={}
    for arm,p in ps.items():
     vis=trial(g,b,slot,u,arm,'probe',3,p['probe']);hist[arm]=vis
     if arm not in ('classic','recheck_old','check_other'):
      outc=vis['event'][p['channel']];pi=p['pi'];po=posterior(p,outc);mass=np.asarray(p['mass']);Lh=np.asarray(p['L']);assert np.isclose(mass.sum(),1) and np.allclose(Lh.sum(-1),1) and p['probe'] in cd['menu']
      score=dict(pi=pi,post=po,prior_nom=p['pre'],if_read=p['route'][outc],channel=p['channel'],gain=p['gain'],mass=p['mass'],pred_h=p['L'],event=outc,diff_h=float(abs(Lh[1]-Lh[2]).sum()/2),could_flip=float(mass[np.array(p['route'])!=p['pre']].sum()),side_rank=cd['menu'].index(p['probe']))
     else:score={}
     proof[u][arm]=dict(probe=p['probe'],receipt=vis['y'][:3],**score)
    return dict(uid=u,plans=ps,history=hist)
   def closepacket(pkt,b,slot,g):
    u=pkt['uid'];cd=state['cards'][u]
    for arm,p in pkt['plans'].items():
     first=pkt['history'][arm];j,post=nomination(arm,p,first,cd,parent);_,(j1,p1)=pop('nominate',g,b,slot,u,arm);same(j,j1);same(post,p1);v=trial(g,b,slot,u,arm,'confirm',4,cd['targets'][j]);ss=settled(cd,p,first,j,v);locked=cd['targets'][ss] if ss>=0 else -1;pop('settled',g,b,slot,u,arm,locked);state['locks'][u][arm]=locked;proof[u][arm].update(nominated=j,confirmed=v['y'][:3],out=ss)
   for batch in range(8):
    for nn,(u,rt) in enumerate(expected[batch]):
     wave=int(u.split(':')[0]);ix,_=pop('arrive',batch,u);r=rows[u];assert r['rt']==rt;ids_all.add(rt);ct.update(ordinary=1,failed=r['failed']);a,ai=R[wave][k,r['first'][0]];rf,ri=R[wave][k,r['first'][1]];assert ri<ix;nativecost['ordinary_steps']+=steps(a)+steps(rf)
     bt=basecheck(R[wave],M[wave],k,r,N)
     if bt is None:continue
     ps,cx,x,ik,bs=bt;assert ik<ix and r['q']==Context(a[9],r['g'],r['opts'],*md[k]).q;basis[u]=bt;bills[u]={};nativecost.update(base_steps=bs,base_tickets=3)
     cd=case(u,batch,r,cx,x,ps);inc=cd['inc'];ct.update(eligible=1,supported=inc,opened=1-inc);pop('register',batch,u,inc);state['cards'][u]=cd;state['locks'][u]={a:r['base'] for a in (SUP if inc else ('v416',*OPEN))};proof[u]={}
     if inc:
      pkt=openpacket(u,batch,nn,'supported');closepacket(pkt,batch,nn,'supported')
     else:reg.register(cd['old'])
    end=reg.allowance(batch);pop('budget',batch,paid,end)
    for slot in range(paid,end):
     ix,(issued,)=pop('oldgrant',batch,slot);op=reg.grant('learn',batch,slot);same(op,issued);u=op['uid'];side=op['side'];dep=op['depth'];cd=state['cards'][u];v=trial('open',batch,slot,u,'v416','ordinary_revisit',3+dep,cd['targets'][side]);ret=reg.pay('learn',batch,slot,u,side,v['y']);locked=cd['targets'][ret] if ret>=0 else -1;pop('oldkeep',batch,slot,u,locked);state['locks'][u]['v416']=locked
     if slot%2==0:
      assert state['packet'] is None;u=choose_case(state['cards'],state['assigned'],reg,batch);state['assigned'].append(u);state['packet']=openpacket(u,batch,slot,'open')
     else:closepacket(state['packet'],batch,slot,'open');state['packet']=None
    paid=end
    if batch==3:
     snap=dp/'midpanel.json';pop('reload',batch,sha(snap));sn=read(snap);same(sn['reg'],json.loads(reg.save()));same(sn['state'],state);reg=Registry.restore(parent,encode_json(sn['reg']));state=sn['state']
   seal,(locks,)=pop('seal');assert locks==state['locks']==read(dp/'locks.json');last,_=pop('end',len(basis),paid);assert next(events,None) is None and set(held)==set(basis)==set(locks) and set(rows)=={u for l1 in expected for u,_ in l1} and dat['paid']==paid and known=={(u,key) for u,z in rd.items() for key in z}
   ct['open_tickets_per_arm']+=paid;localcost=Counter()
   for u,(ps,cx,x,ik,bs) in basis.items():
    r=rows[u];wave=int(u.split(':')[0]);cd=state['cards'][u];targs=cd['targets'];future=held[u];assert len(future)==8
    for t,z in enumerate(future,8):assert set(verify_trip(R[wave],k,r,z,ps,t,seal,last,'held'))==set(targs)
    Y=[np.array([entry(z,j) for z in future],int) for j in targs];us=[int(v[:,1].sum()) for v in Y];gs=[int(v[:,2].sum()) for v in Y];h=(0 if max(us)<=0 else 1 if us[0]>us[1] else 2 if us[1]>us[0] else 3)
    for a,v in bills[u].items():localcost[(cd['inc'],a)]+=v['tickets']
    items.append(dict(i=i,k=k,w=w,u=u,rt=r['rt'],inc=cd['inc'],birth=cd['birth'],base=r['base'],targets=targs,whole=[cd['rules'][str(j)] if str(j) in cd['rules'] else cd['rules'][j] for j in targs],utility8=us,goal8=gs,halves=[[int(z[:4,1].sum()),int(z[4:,1].sum())] for z in Y],h=h,locks=locks[u],bill=bills[u],trace=proof[u]))
   for a in ('v416',*OPEN):assert localcost[(0,a)]==paid
   ninc=sum(cd['inc'] for cd in state['cards'].values())
   for a in SUP:assert localcost[(1,a)]==2*ninc
 # Check all new blind ordinary root IDs against every training ordinary root ID in matching source.
 train=D/('wire_practice' if wire else 'practice1')/'capture'/str(i);trainids=set()
 for f in train.glob('*_practice/public_before.npz'):
  with np.load(f) as z:trainids.update(int(a) for k in 'UT' for a in z[k+'_ids'])
 assert not ids_all.intersection(trainids)
 p=out/'stored'/f'{i}.json.gz'
 with gzip.open(p,'xt',encoding='utf8',compresslevel=1) as f:f.write(encode_json(items))
 return dict(i=i,counts=ct,physical=phys,other_cost=nativecost,shard=sha(p),n=len(items),same_source_train_blind_root_overlap=0)
if __name__=='__main__':
 o=D/sys.argv[1];s=read(o/'start.json');end=read(o/'exit.json');assert end['complete'] and all(sha(D/n)==h for n,h in s['hash'].items()) and sha(weights(s['wire']))==s['checkpoint'] and sha(selected416(False))==s['parent'];(o/'stored').mkdir(exist_ok=True)
 with ProcessPoolExecutor(len(s['ids'])) as ex:rs=list(ex.map(worker,[(i,o,s['wire']) for i in s['ids']]))
 for r,x in zip(rs,end['workers']):assert r['counts']==x['counts'] and r['physical']==x['physical']
 dump(o/'audit.json',dict(complete=True,workers=rs));print('public plans, issued actions and native returns reproduced',[(r['counts']['eligible'],r['counts']['open_tickets_per_arm']) for r in rs])


