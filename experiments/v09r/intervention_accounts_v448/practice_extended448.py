from world448 import *
from learner448 import Planner,K
from policy447 import Predictor as Previous
from rich448 import Receiver
from amend448 import Amendment
BASIS='basis';OLD='round_a';FINAL='round_b'
ARMS=('self','ordinary','random','terminal','masked','misbound','direct','basis','previous_round','legacy447','legacy_sign','rich_self','sparse_self','rich_ordinary','parent_account','proposed_account','adopted_account')
def verify(nom,F,deltas):
 return int(nom if sum(deltas)>0 else F)
def plan_one(net,H,how,hold,rng,explore=False):
 q,c=net.choose(H,hold,how,rng);top=[q,c]
 if explore and rng.random()<.2:q,c=net.choose(H,hold,'random',rng)
 eligible=sum(len(relevant(qq)) for qq in EDGE if qq!=hold);prob=(.8*int(top==[q,c])+.2*int(q in EDGE and q!=hold and c in relevant(q))/eligible) if explore else 1.
 return dict(q=int(q),c=int(c),top=top,pi=prob,cert=net.sign(H,q,c))
def collection_job(job):
 i,ph=job;active=ph!='field';o=ROOT/ph;seed=4489613+1981*i+list(START).index(ph)*9007;rng=np.random.default_rng(seed);ct=Counter();rows=[];stuff=old.tools447();name=BASIS if ph=='active_a' else OLD if ph=='active_b' else FINAL;net=Planner(name);ns={'self':net}
 if not active:ns.update(basis=Planner(BASIS),previous_round=Planner(OLD));legacy=Previous('extended_model')
 assert ph in ('active_b','field');base_net=ns.get('basis') if not active else Planner(BASIS);amend=Amendment();adopt=rd(ROOT/'adoption.json')['adopted'] if not active else False
 if not active:readers={'rich':Receiver('rich',net),'sparse':Receiver('sparse',net)}
 labs=('self','parent_account','proposed_account') if active else ARMS
 with gzip.open(o/('raw_%d.jsonl.gz'%i),'xt',encoding='utf8',compresslevel=1) as file:
  def note(k,v):file.write(enc([k,v])+'\n')
  for src,boards in cases(i,ph,o,ct):
   note('case',src);pairs,sourcebill=old.inherited(src,boards,stuff,note,ct)
   for b,(j,lan) in enumerate(pairs):
    v=lan[1];base=admission(v);ct['branches']+=1;note('entry448',[b,base,sourcebill])
    if not v['g']:continue
    ct['eligible']+=1;hold=int(rng.choice(EDGE));F=int(v['F']);X=v['X'];ctx={nm:nmnet.context(X,F) for nm,nmnet in ns.items()};H=ctx['self'];memo={};prior=net.reserve(H,H['w'],hold);records=[];polset={}
    for arm in labs:
     if arm in ('parent_account','proposed_account','adopted_account'):
      if 'parentH' not in polset:polset['parentH']=base_net.context(X,F) if active else ctx['basis']
      dd=records[0]['d'];q,c=dd['q'],dd['c'];d=dict(q=q,c=c,pi=1.,top=dd['top'],cert=base_net.sign(polset['parentH'],q,c));
      if arm!='parent_account':d['new_account']=amend.sign(base_net,polset['parentH'],q,c,hold)
     elif arm=='rich_ordinary':d={**records[1]['d']}
     elif arm.startswith('legacy'):
      if 'legacyQ' not in polset:
       lp=legacy.propose(X,v['V']==F);polset['legacyQ']=lp
      d=dict(q=P.index(tuple(sorted((v['inc'],v['V'])))),c=-1,pi=1.,top=None,cert=None)
     elif arm=='direct':d=dict(q=-1,c=-1,pi=1.,top=None,cert=None)
     elif arm in ('terminal','masked','misbound','rich_self','sparse_self'):d={**records[0]['d']}
     else:
      nn=ns.get(arm,net);HH=ctx.get(arm,H);d=plan_one(nn,HH,'ordinary' if arm=='ordinary' else 'random' if arm=='random' else 'design',hold,rng,active)
     records.append(dict(arm=arm,d=d));note('signed448',[b,arm,hold,d,legacy.sign(polset['legacyQ']) if arm=='legacy447' else None])
    for rec in records:
     arm,d=rec['arm'],rec['d'];q,c=d['q'],d['c'];nn=ns.get(arm,net);HH=ctx.get(arm,H)
     if arm in ('parent_account','proposed_account','adopted_account'):HH=polset['parentH'];nn=base_net
     if q>=0 and q not in memo:
      z=obs(j,100,P[q]);memo[q]=(z,witness(z,src['r'],src['g'],[q])[0]);note('purchase448',[b,q,z]);ct['unique_purchase_steps']+=costs(z)
     pred0=nn.reserve(HH,HH['w'],hold);s=-1;fee=0 if q<0 else costs(memo[q][0]);rho=0.;unevid=False
     if arm.startswith('legacy'):
      pp,ss=memo[q];uu,sy,_=old.feature(pp,v['inc'],v['V'],src['r'],src['g']);ls=legacy.symbol(uu,sy);nom=int(v['V']);wp=HH['w'];rec['ls']=ls;rec['lsy']=sy
     elif q<0:wp=HH['w'];nom=nn.update(HH,0,0,0,'ignore')[1]
     else:
      s=int(memo[q][1][c]);route={'terminal':'end_only','masked':'ignore','misbound':'scramble'}.get(arm,'full');wp,nom=nn.update(HH,q,c,s,route)
      if arm in ('rich_self','sparse_self','rich_ordinary'):wp,nom=readers['sparse' if arm=='sparse_self' else 'rich'].use(HH,X,q,c,s,memo[q][0],wp)
      if HH['rival']:
       u,v2=HH['u'],HH['v'];rho=float(np.log(wp[u]/wp[v2])-np.log(HH['w'][u]/HH['w'][v2]));unevid=bool(HH['tv'][q*J+c]<1.e-10)
     pred=nn.reserve(HH,wp,hold);rec['rev_on']=False
     if arm in ('proposed_account','adopted_account'):
      on,pa,na=amend.update(nn,HH,q,c,s,wp,hold);rec['rev_on']=on
      if arm=='proposed_account' or adopt:pred,nom=pa,na
     mov=float(.5*abs(wp-HH['w']).sum());rec.update(s=s,fee=fee,nom=nom,wp=wp,pred=pred,pred0=pred0,rho=rho,mov=mov,unevid=unevid);note('nom448',[b,arm,s,nom,fee,wp,pred,rec['rev_on']]);assert s<0 or (q>=0 and s==memo[q][1][c])
    # Nominations and all out-of-intervention forecasts have been issued before any independent normal confirmation.
    used={};wants=set()
    for rec in records:
     if rec['arm'].startswith('legacy'):wants.add((130,int(v['inc']),int(v['V'])))
     elif rec['nom']!=F:
      for t in (130,131,132):wants.add((t,F,rec['nom']))
    for t,x,y in sorted(wants):
     zz=obs(j,t,(x,y));used[t,x,y]=zz;note('whole448',[b,t,x,y,zz]);ct['unique_whole_steps_as_pairs']+=costs(zz)
    for rec in records:
     arm=rec['arm'];nom=rec['nom']
     if arm.startswith('legacy'):
      pp=used[130,int(v['inc']),int(v['V'])];uu,sy,price=old.feature(pp,v['inc'],v['V'],src['r'],src['g']);s2=legacy.symbol(uu,sy);lp=polset['legacyQ'];mu=float(lp['mu2'][0,rec['ls'],s2]) if arm=='legacy447' else int(sy if sy else rec['lsy']);fin=int(v['V'] if mu>0 else v['inc'] if mu<0 else F);delta=[int(sy)]
     elif nom==F:price=0;delta=[];fin=F
     else:
      pp=[used[t,F,nom] for t in (130,131,132)];price=sum(costs(p) for p in pp);delta=[effect(p,src['g'])[nom]-effect(p,src['g'])[F] for p in pp];fin=verify(nom,F,delta)
     rec.update(fin=fin,whole=price,ds=delta);note('seal448',[b,arm,nom,fin,rec['fee'],price,delta])
    check=[]
    for t in range(170,174):
     pp=obs(j,t,P[hold]);note('reserved448',[b,hold,pp]);check.append(witness(pp,src['r'],src['g'],[hold])[0]);ct['reserved_steps']+=costs(pp)
    YY=[]
    for t in range(270,270+(24 if active else 48)):
     pp=obs(j,t,range(4));note('application448',[b,pp]);YY.append(list(effect(pp,src['g']).values()));ct['application_steps']+=costs(pp)
    row=dict(rt=src['root'],br=b,goal=src['g'],rules=src['r'],F=F,X=X,reserve=hold,check=check,Y=YY,sourcebill=sourcebill,C1=v['C1'],C2=v['C2'])
    if active:
     w=records[0];row.update(q=w['d']['q'],c=w['d']['c'],s=w['s'],fee=w['fee'],pi=w['d']['pi'],top=w['d']['top'],rev_nom=[z['nom'] for z in records[1:]],rev_fin=[z['fin'] for z in records[1:]],rev_whole=[z['whole'] for z in records[1:]],rev_pred=[z['pred'] for z in records[1:]],rev_on=records[2]['rev_on'],nom=w['nom'],fin=w['fin'],whole=w['whole'],rival=H['rival'],pre=prior,after=w['pred'])
    else:
     for key in ('q','c'):row[key]=[w['d'][key] for w in records]
     for key in ('s','fee','whole','nom','fin','rho','mov','unevid','pred','pred0'):row[key]=[w[key] for w in records]
     row.update(ante=H['w'],mode_vals=H['mu'],modes=[H['u'],H['v']],rev_on=records[labs.index('proposed_account')]['rev_on'],rival=H['rival'],rival_actions=[H['act'][H['u']],H['act'][H['v']]],certs=records[0]['d']['cert']['probabilities'],dist=records[0]['d']['cert']['dist'],expected_gain=records[0]['d']['cert']['value'])
    rows.append(row)
   note('end',src['root'])
   if ct['enrolled']%140==0:file.flush();print(ph,i,ct['enrolled'],flush=True)
 return store_shard(o,i,ct,rows)
if __name__=='__main__':
 ph=sys.argv[1];assert ph in ('active_a','active_b','field');nm=BASIS if ph=='active_a' else OLD if ph=='active_b' else FINAL
 start(ph,['PROTOCOL.md','MODEL.md','world448.py','learner448.py','practice448.py',nm+'/lock.json','practice_extended448.py','amend448.py','amendment/lock.json','REVISION.md','rich448.py','READER.md']+(['adoption.json','readers/lock.json',BASIS+'/lock.json',OLD+'/lock.json'] if ph=='field' else []))
 with ProcessPoolExecutor(8) as pp:out=list(pp.map(collection_job,[(i,ph) for i in range(8)]))
 done(ph,out)

