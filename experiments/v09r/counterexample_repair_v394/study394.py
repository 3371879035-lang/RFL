from world394 import *
import copy
def S(b,z,g):return int(score(b,z,g))
def seeds(i,k,j,c):return c['seed']+2111*i+521*j+59*(k=='T')
def rules_state(m):return copy.deepcopy(m.state())
class Study(World):
 def __init__(self,i,c,r):
  super().__init__(i,c,r);self.L={(k,a):Learner(seeds(i,k,0,c),c['max_rows']) for k in K for a in ARMS};self.P={(k,a):dict(stage='free') for k in K for a in ARMS};self.sn={};self.selected={};self.snap('initial')
 def snap(self,name):
  self.sn[name]={k+'/'+a:rules_state(m) for (k,a),m in self.L.items()};put(self.d/(name+'.json'),self.sn[name])
 def discovery(self,j,Q,d,native):
  fact={};sub={};P={};tot=Counter();feedback={};updates={};cost=Counter()
  for k,z in Q.items():
   n=len(z['ids']);g=z['g'];rng=np.random.default_rng(seeds(self.i,k,j,self.c));order=rng.permutation(n).tolist();offs=[int(a) for a in order if z['reach'][a]];pros={}
   # These ordinary random commitments know neither agent's success nor surprise. All roots are real first attempts.
   for h in offs:pros[h]=self.L[k,'practice'].question(z['x'][h],z['sig'][h],z['base'][h],z['legal'][h],rng,True)
   P[k]=dict(schedule=offs,prospective=pros);fact[k]=[]
  put(d/'ordinary_practice_drawn_before_service.json',P)
  for k,z in Q.items():
   n=len(z['ids']);g=z['g']
   for h in range(n):
    ref,_=native.run(k,z,h,'reference','reference');row={'ref':ref};anchor,_=native.run(k,z,h,'policy','anchor');row['anchor']=anchor
    for ar in ARMS:
     nm=k+'/'+ar;m=self.L[k,ar];q,_=native.run(k,z,h,'policy','service/'+ar,m.ret);row[ar]=q;cost[nm+'/service_steps']+=q['steps'];cost[nm+'/service_n']+=1;got=S(ref['bit'],q['bit'],g[h]);base=S(ref['bit'],anchor['bit'],g[h]);cost[nm+'/service_net_vs_anchor']+=got-base
    fact[k].append(row)
  put(d/'own_first_attempts.json',fact)
  for k,z in Q.items():
   rng=np.random.default_rng(seeds(self.i,k,j,self.c)+901);ordinary=P[k]['schedule'];n=len(z['ids']);g=z['g'];re=z['reach'];pros=P[k]['prospective']
   for ar in ARMS:
    m=self.L[k,ar];nm=k+'/'+ar;oh=[h for h in ordinary if not(fact[k][h][ar]['bit']&int(g[h]))];keys={};fail=[]
    if ar=='directed':
     for h in oh:
      bit=fact[k][h][ar]['bit'];own=fact[k][h][ar];action=own['req4'];prob=z['heads'][h,action,:,bit].mean();miss=1-float(prob);keys[h]=dict(surprise=miss,forecast_valid_for_default_suffix=own['req5']<0 or own['req5']==own['nom5']);fail.append((miss if keys[h]['forecast_valid_for_default_suffix'] else 0.,float(rng.random()),h))
     fail=[h for _,_,h in sorted(fail,reverse=True)]
    used=set();cards=[];natural=iter(ordinary);failed=iter(fail)
    def next_one(it):
     for h in it:
      if h not in used:return h
     return None
    for t in range(len(ordinary)):
     ask=(ar=='directed' and t%3!=0);h=next_one(failed) if ask else None
     if h is None:h=next_one(natural);ask=False
     if h is None:break
     used.add(h);card=m.question(z['x'][h],z['sig'][h],z['base'][h],z['legal'][h],rng) if ask else dict(pros[h]);card=dict(card,h=h,root=int(z['ids'][h]),failed_trigger=ask,failure_id=fact[k][h][ar]['id'] if ask else None,own_terminal=fact[k][h][ar]['bit'] if ask else None,surprise=keys[h]['surprise'] if ask and keys[h]['forecast_valid_for_default_suffix'] else None);cards.append(card)
    sub[nm]=cards
  put(d/'questions_before_interventions.json',sub)
  for k,z in Q.items():
   n=len(z['ids']);g=z['g']
   for ar in ARMS:
    nm=k+'/'+ar;m=self.L[k,ar];cash=self.c['credit']-4*n;cost[nm+'/query_preview_steps']+=4*n;cost[nm+'/allowance']+=self.c['credit'];rr=[]
    for card in sub[nm]:
     if cash<70:break
     h=card['h'];u=card['u'];v=card['v'];b=int(z['base'][h]);ref=fact[k][h]['ref'];qs=[];ls=[];ns=[];total=ref['steps']
     for ai,uu in enumerate((-1,u)):
      stage=[]
      for bb,vv in enumerate((-1,v)):
       r,l=native.run(k,z,h,'literal','ask/'+ar+'/'+str(ai)+str(bb),uv=(uu,vv));stage.append(r);qs.append(r);total+=r['steps']
       if bb==0:ls.append(l);ns.append(r['nom5'])
      assert stage[0]['nom5']==stage[1]['nom5'] and stage[0]['req4']==stage[1]['req4']
     assert total<=70 and qs[0]['bit']==fact[k][h]['anchor']['bit'];cash-=total;cost[nm+'/query_steps']+=total;cost[nm+'/comparisons']+=1;bits=[r['bit'] for r in qs];y=np.array([S(ref['bit'],bt,g[h]) for bt in bits]);a,b5,joint=y[2]-y[0],y[1]-y[0],y[3]-y[0];effect=[int(a>0),int(b5>0),int(joint>0 and a<=0 and b5<=0),int(min(y)<y[0])];root=int(z['ids'][h]);fold=int(hashcode([root],394117)[0]%2);mem=dict(x=z['x'][h].copy(),sig=z['sig'][h].copy(),root=root,g=int(g[h]),base=b,legal=z['legal'][h].copy(),u=u,v=v,nom=ns,z=ls,Y=y.tolist(),effects=effect,fold=fold,bits=bits,p4=z['heads'][h,[b,u]].copy());m.observe(mem);rr.append(dict(h=h,root=root,u=u,v=v,paths=qs,ref=ref['id'],B=ref['bit'],bits=bits,Y=y.tolist(),effects=effect,fold=fold,bill=total,interaction=int(joint-a-b5),consensus=bool(z['cons'][h])))
    feedback[nm]=rr
    if j%8==5 and self.P[k,ar]['stage']=='free':
     m.propose();updates[nm]=dict(proposal=m.draft,fit=m.last)
     if m.draft:self.P[k,ar]=dict(stage='challenge',challenge_w=0,x=[],challenge_d=[],judge_w=0,judge_rows=[])
  put(d/'experienced_interventions.json',feedback);put(d/'new_explanations.json',updates);return cost
 def examine(self,j,Q,d,native,phase):
  c=self.c;cards={};ret={};out={};money=Counter()
  for k,z in Q.items():
   n=len(z['ids']);perm=np.random.default_rng(seeds(self.i,k,j,c)+799).permutation(n);budget=c['challenge_max' if phase=='challenge' else 'judge_max']
   for ar in ARMS:
    m=self.L[k,ar];p=self.P[k,ar];nm=k+'/'+ar;ids=[]
    if p['stage']==phase:
     q=m.draft;ids=[int(h) for h in perm if z['reach'][h] and (q['u']<0 or z['legal'][h,q['u']]) and match(q['gate'],z['x'][h])]
    cards[nm]=dict(stage=p['stage'],n=n,eligible=len(ids),draw=ids[:budget],draft=m.draft if p['stage']==phase else None,refine=m.refine if p['stage']==phase else None)
  put(d/'prospective_scope_trial.json',cards)
  for k,z in Q.items():
   for ar in ARMS:
    p=self.P[k,ar];m=self.L[k,ar];nm=k+'/'+ar;out[nm]=[];money[nm+'/preview_steps']+=4*len(z['ids'])
    if p['stage']!=phase:continue
    for h in cards[nm]['draw']:
     ref,_=native.run(k,z,h,'reference',ar+'/ref');v={};ys={}
     for which in (('ret','draft') if phase=='challenge' else ('ret','draft','refine')):
      v[which]=native.run(k,z,h,'policy',ar+'/'+which,m.rules(which))[0];ys[which]=S(ref['bit'],v[which]['bit'],z['g'][h])
     if phase=='challenge':p['x'].append(z['x'][h]);p['challenge_d'].append(ys['draft']-ys['ret'])
     else:p['judge_rows'].append((ys['draft']-ys['ret'],ys['refine']-ys['ret']))
     out[nm].append(dict(root=int(z['ids'][h]),h=h,ref=ref,paths=v,y=ys));money[nm+'/actual_steps']+=ref['steps']+sum(r['steps'] for r in v.values())
    if phase=='challenge':
     p['challenge_w']+=1
     if len(p['x'])>=12 or p['challenge_w']>=3:
      what=m.challenge(p['x'],p['challenge_d']);ret[nm]=dict(event=what,n=len(p['x']),d=p['challenge_d'],draft=m.draft,refine=m.refine);p['stage']='judge'
    else:
     p['judge_w']+=1
     if len(p['judge_rows'])>=12 or p['judge_w']>=3:
      v=np.asarray(p['judge_rows']).reshape(-1,2).sum(0);pick=('ret','refine','draft')[int(np.argmax([0,v[1],v[0]]))];ret[nm]=dict(event='judge',n=len(p['judge_rows']),diff=v.tolist(),pick=pick,challenged=m.draft,refine=m.refine);m.keep(pick);self.P[k,ar]=dict(stage='free')
  put(d/'tried_whole_policies.json',out);put(d/'changes_after_trial.json',ret);return money
 def evaluate(self,ph,j,Q,d,native):
  acts={};summary={};ro={};cost=Counter()
  for k,z in Q.items():
   zz={'reference':('reference',None,None),'anchor':('policy',[],None),'inherited':('inherited',[],None)}
   for ar in ARMS:
    nm=k+'/'+ar;m=self.L[k,ar];zz[ar]=('policy',m.ret,None);zz[ar+'/draft']=('policy',m.rules('draft'),None);zz[ar+'/refine']=('policy',m.rules('refine'),None);zz[ar+'/weights']=('weights',m.weights().tolist(),None);zz[ar+'/early_only']=('policy',m.ret,'early_only');zz[ar+'/late_only']=('policy',m.ret,'late_only')
    if ph=='blind':
     for st in self.sn:
      zz[ar+'/'+st]=('policy',self.sn[st][nm]['ret'],None)
     zz[ar+'/selected']=zz[self.selected[nm]]
   acts[k]=zz
  put(d/'frozen_controllers_before_first_task.json',acts)
  for k,z in Q.items():
   rr=[];T=defaultdict(Counter);n=len(z['ids'])
   for h in range(n):
    v={};y={};reuse={}
    for name,(mode,obj,cut) in acts[k].items():
     # Reuse ONLY identical literal first decision AND identical complete remaining program before outcome. Native path ids let readback verify every alias.
     if mode=='reference':key=('reference',)
     elif mode=='weights':
      legal=z['legal'][h];b=z['b'][h];a0=int(choose(((z['d4'][h]*np.asarray(obj)).sum(1))[None],(~(legal&(np.arange(4)!=b)))[None],np.array([b]))[0]);key=('plan',a0,-1,'[]')
     elif mode=='inherited':key=('plan',int(z['b'][h]),-1,'[]')
     else:
      aa,r=apply(obj,z['x'][h],int(z['base'][h]),z['legal'][h]);aa=int(z['base'][h]) if cut=='late_only' else aa;late=r['v'] if r and cut!='early_only' else -1;guard=r['after'] if late>=0 else [];key=('plan',int(aa),int(late),json.dumps(guard))
     if key in reuse:nv=reuse[key]
     else:
      nv=native.run(k,z,h,mode,name,rules=obj if mode=='policy' else None,weights=obj if mode=='weights' else None,cut=cut)[0];reuse[key]=nv
     v[name]=nv
    ref=v['reference']['bit'];y={nm:S(ref,r['bit'],z['g'][h]) for nm,r in v.items()};baseline=y['anchor'];rr.append(dict(h=h,root=int(z['ids'][h]),paths=v,y=y))
    for nm,yy in y.items():T[nm].update(n=1,net=yy,relative=yy-baseline,help=int(yy>baseline),hurt=int(yy<baseline))
   if ph=='trial':
    for ar in ARMS:self.selected[k+'/'+ar]=max(('anchor',ar,ar+'/weights','inherited'),key=lambda nm:T[nm]['net'])
   ro[k]=rr;summary[k]=T
  put(d/'scored_tasks.json',ro);put(d/'summary.json',summary);return cost
 def block(self,ph,j):
  part=('discover' if j%8<6 else ('challenge' if j%8==6 else 'judge')) if ph=='practice' else ph;size=self.c['pool'] if part=='discover' else self.c['assess_pool'] if ph=='practice' else None;Q,state,d,up,cm=self.panel(ph,j,size)
  put(d/'state_before.json',{k+'/'+a:self.L[k,a].state() for k,a in self.L})
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
   nat=Native(self,log)
   if part=='discover':co=self.discovery(j,Q,d,nat)
   elif ph=='practice':co=self.examine(j,Q,d,nat,part)
   else:co=self.evaluate(ph,j,Q,d,nat)
   co.update(episodes=nat.n,steps=nat.steps);co.update(cm);co.update({'up/'+k:int(v) for k,v in up.items()});put(d/'cost.json',dict(part=part,cost=co))
  self.st.s.free(state);return part,co

