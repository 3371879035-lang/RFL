from pathlib import Path
import json
old=Path('../unified_revision_formal_rfl_v533')
src=old/'dev'
dest=Path('dev')
dest.mkdir()
def read(f):return json.loads(f.read_bytes())
def save(f,s):
 f.open('x',encoding='utf8',newline='\n').write(s if isinstance(s,str) else json.dumps(s,indent=1,ensure_ascii=False))
def shift(x):
 if isinstance(x,list):return [shift(v) for v in x]
 if isinstance(x,dict):return {k:shift(v) for k,v in x.items()}
 if x>10**15:
  assert str(x).startswith("165")
  return x+400000000000000
 return x
for f in ['roots.json','design.json','space_roots.json','extra.json']:save(dest/f,shift(read(src/f)))
save(dest/'old.json',{str(Path('../..')/old.name/k):v for k,v in read(Path('before533.json')).items()})
for f in ('space_source.json','choice.json'):save(dest/f,read(src/f))
locks=json.loads(json.dumps(read(src/'locks.json')).replace('533','534').replace('before532','before533'))
locks['lockE.json']+=['loop534.py','loopcheck.py']
save(dest/'locks.json',locks)
for f in ['stageA.md','stageB.md','stageC.md','stageP.md','stagePost.md','probe.md','METHOD.md']:
 save(dest/f,(src/f).read_text(encoding='utf8').replace('533','534'))
p=(old/'PROTOCOL.md').read_text(encoding='utf8').replace('v533','v534').replace('16510–16581','16910–16981').replace('16710–16781','17110–17181')
p+="""
## v534 优先条款：训练期先行动，再看反馈，再估计后续终局
不设微先导，E/P 为训练前置，开发、正式阈值同上。通道11并非原先只有直接BCE，仍保留其原有的支持、排序和检索损失。新增只作用于每复本 k=2 既有1250次更新。每臂每次同索引12个菜单，原scope_bce权重.10不动；另加.10×BCE(logit11,闭环率)+1×同菜单去均值(预测概率−闭环率)的均方。三臂相同，包括强普通；摘要仍屏蔽轨迹与回放。无新增神经参数。
训练期闭环标签是一次策略迭代，不是最终集成策略的自评分。每复本4096个独立训练scope根中，全部入场双失根构造完整合法首改池，原直接监督保留全池。闭环监督菜单按三臂冻结k=1各前二，按名次再按r/s/d去重，不足8以ROOT固定排列补齐。三臂同根同8项均实际实践、同带11收新回执；每臂用自己的冻结模型在新回执下检索七槽，含A/O及各B/AB。终期私有头尚未形成，训练期续程采用当前七槽公开输出的折外岭修订：按根模4留一，901–932独立训练带的每个挑战者相对A净增为标签，特征为既有七列菜单中心差及七列挑战者均值相对A，岭0.05；选预测净增最高者，非正守A。该临时策略不部署，不跨复本，共用训练带但各臂不共享策略。所有菜单先封存，所有折外终案再次封存后，才打开801–832独立训练带计算各自终案双达标率和直接值。记录严格逆序及两半都逆序同向；这些是描述性统计，不作门控或同权重因果推断。推理仍用完整首改池。
三复本终期：每臂每反馈层均让原始双头提名和折外中心重排提名独立竞争。分别对各自的提名按上文原始符号/18列/25列同源四折校准与独立trial选型，采纳总净增更高的提名器胜，平手优先原始提名。训练后全冻结。正式新根新权重同规则。相同预算指同样本、参数、更新、模拟机会及部署步数，不声称实际耗时或浮点操作逐条相同。正式放行不依赖任何旧结果。
"""
for d in [Path('.'),dest]:save(d/'PROTOCOL.md',p)
for f in old.glob('*.py'):
 if f.name.startswith('build'):continue
 s=f.read_text(encoding='utf8').replace('533','534').replace('unified_general_formal_rfl_v532',old.name).replace('before532','before533').replace('==662 and','==659 and').replace('999f5d02b6b5207ade5f68ec8b0ce4c5fa86cbec0df6327463174656f4bf24d5','8df18ed7bab15f6036796d941c46b4c40d13bcfdd37bf971b12d08d69a46e18f')
 s=s.replace(" z=r[tag][key]", " if tag not in r:continue\n z=r[tag][key]").replace(" row=report['B']", " if ('B' if k=='B' else 'C') not in report:continue\n row=report['B']")
 save(Path(f.name.replace('533','534')),s)
save(dest/'loop534.py',"\"\"\"Frozen k1 behaviour, root-cross-fitted one-step policy improvement, then independent valuation.\"\"\"\nfrom core534 import *\nfrom ceiling534 import Graph,single\nfrom post534 import fit\nfrom switch534 import design\n\ndef propose(h):\n Q=h['Q'];o=h['o'];r=h['r']\n s=State(0,[],None);s.observe((),o,False)\n prior=[]\n for a in 'rsd':\n  s.name=a+'1';prior.append(s.estimate(Q,s.left)[:,11])\n prior=np.array(prior)\n order=np.argsort(-prior,kind='stable')[:,:2].T.flatten().tolist()\n seq=np.random.default_rng(r).permutation(len(Q)).tolist()\n ids=list(dict.fromkeys(order+seq))[:8]\n assert len(ids)==8\n sp=task(r,0,11,native.schedule(r,'flow',1)[0])\n receipts=[play(sp,Q[i]) for i in ids]\n menus=[];out=[]\n for a in 'rsd':\n  qq=[];oo=[]\n  for i,v in zip(ids,receipts):\n   q=Q[i]\n   # Same observation and query structure as the ensemble at deployment.\n   z=s.clone();z.name=None;z.observe(q,v,False);z.name=a+'1'\n   pool=[q+(b,) for b in active(v)]\n   sel=retrieve(z,pool)\n   menu=[q,()]+[u for j in sel for u in (pool[j][1:],pool[j])]\n   assert len(menu)==16\n   qq.append(menu);oo.append(z.estimate(menu,z.left))\n  menus.append(qq);out.append(oo)\n return dict(r=r,prior=prior,ids=ids,v=receipts,Q=menus,logits=np.array(out))\n\ndef grades(item):\n row,pick=item\n r=row['r'];law=native.schedule(r,'flow',1)[0]\n if pick is None:\n  t0=901;sets=row['Q']\n else:\n  t0=801;sets=[[[q[j]] for q,j in zip(lst,p)] for lst,p in zip(row['Q'],pick)]\n bits=[];cost=0\n for t in range(t0,t0+32):\n  graph=Graph(task(r,0,t,law))\n  vals=[single(graph,q) for s in sets for menu in s for q in menu]\n  bits.append([x[0] for x in vals]);cost+=sum(len(x[1]) for x in vals)\n return np.asarray(bits,np.uint8).reshape(32,3,8,-1),cost\n\ndef features(row):\n p=prob(row['logits'].astype(float))\n return np.array([[design(z,v['bit']) for z,v in zip(M,row['v'])] for M in p])\ndef prepare(train):\n h=jobs(propose,[z for z in train if 'Q' in z]);dump('L.plan',h)\n seal('L.seal',['L.plan','lockScope.json','S.pool'])\n put('L.open',dict(time=time.time(),seal=sha('L.seal')))\n y=jobs(grades,[(z,None) for z in h]);dump('L.fit',y)\n # Anchor at A. First seven features model menu-relative rescue, last\n # seven carry menu mean relative to A, for absolute acceptance.\n X=[]\n for z in h:\n  p=prob(z['logits'].astype(float));c=features(z)\n  b=np.array([[(t[1:]-t[0]).mean(0)[[5,6,7,8,0,1,2]] for t in M] for M in p])\n  X.append(np.concatenate([c,np.broadcast_to(b[:,:,None,:],c.shape)],-1))\n X=np.array(X);Y=np.array([(u==3).mean(0) for u,_ in y])\n T=Y[:,:,:,1:]-Y[:,:,:,:1]\n ix=np.array([z['r']%4 for z in h]);beta=[];D=np.empty_like(T)\n for k in range(4):\n  w=np.array([fit(X[ix!=k,a].reshape(-1,14),T[ix!=k,a].flatten()) for a in range(3)])\n  beta.append(w)\n  D[ix==k]=np.einsum('nacqj,aj->nacq',X[ix==k],w[:,1:])+w[:,0][None,:,None,None]\n picks=np.concatenate([np.zeros_like(D[:,:,:,:1]),D],-1).argmax(-1)\n dump('L.decisions',(np.array(beta),D,picks))\n return h,picks\n\ndef evaluate(rows,picks):\n y=jobs(grades,list(zip(rows,picks)))\n dump('L.final',y)\n dump('L.data',[(z['ids'],(u[:,:,:,0]==3).mean(0).astype('f')) for z,(u,_) in zip(rows,y)])\n")
save(dest/'loopcheck.py',"\"\"\"Independently reconstruct fixed menus, ridge coefficients, revisions and value targets.\"\"\"\nfrom audit534 import *\nfrom verifyA import verify_episode\ndef review(pool,labels):\n start=check('L.seal');opening=read('L.open')\n assert start<=opening['time']<check('S.seal') and opening['seal']==sha('L.seal')\n h=raw('L.plan');b=raw('L.fit');W,U,P=raw('L.decisions');g=raw('L.final');targ=raw('L.data')\n ix=[];X=[];t=[];base=[];fin=[];seen=[]\n rows=[(z,y) for z,y in zip(pool,labels,strict=True) if 'Q' in z]\n for i,((z,y),v,(bits,_),(chains,_),(ids,target)) in enumerate(zip(rows,h,b,g,targ,strict=True)):\n  assert v['r']==z['r'] and ids==v['ids']\n  ix.append(z['r']%4)\n  J=np.argsort(-v['prior'],kind='stable')[:,:2].T.flatten().tolist()\n  assert ids==list(dict.fromkeys(J+np.random.default_rng(z['r']).permutation(len(z['Q'])).tolist()))[:8]\n  assert bits.shape==(32,3,8,16) and chains.shape==(32,3,8,1) and max(bits.max(),chains.max())<=3\n  assert np.array_equal(target,(chains[:,:,:,0]==3).mean(0))\n  direct=y[0][:,ids];base.append(direct==3);fin.append(chains[:,:,:,0]==3)\n  seen.append([u['bit'] for u in v['v']])\n  p=1/(1+np.exp(-np.clip(v['logits'].astype(float),-30,30)))\n  xx=np.empty((3,8,15,14))\n  for j,a in enumerate(ids):\n   verify_episode(v['v'][j],z['Q'][a]);ax=v['v'][j]['bit']\n   for arm in range(3):\n    q=v['Q'][arm][j]\n    assert q[:2]==[z['Q'][a],()] and all(q[l+1]==q[0]+q[l] for l in range(2,16,2))\n    if P[i,arm,j]==0:assert np.array_equal(direct[:,j],chains[:,arm,j,0])\n    s=p[arm,j]\n    x=s[1:][:,[5,6,6+ax,9-ax,ax-1,2-ax,2] if ax in (1,2) else [5,6,7,8,0,1,2]]\n    xx[arm,j,:,:7]=x-x.mean(0)\n    xx[arm,j,:,7:]=(s[1:].mean(0)-s[0])[[5,6,7,8,0,1,2]]\n  X.append(xx);a=(bits==3).mean(0);t.append(a[:,:,1:]-a[:,:,:1])\n X=np.stack(X);t=np.stack(t);ix=np.array(ix)\n for k in range(4):\n  for a in range(3):\n   R=X[ix!=k,a].reshape(-1,14);d=t[ix!=k,a].ravel()\n   sig=R.std(0);sig[sig==0]=1\n   Z=(R-R.mean(0))/sig\n   w=np.linalg.lstsq(np.vstack((Z,np.eye(14)*np.sqrt(.05*len(Z)))),np.r_[d-d.mean(),np.zeros(14)],rcond=None)[0]/sig\n   b0=d.mean()-R.mean(0)@w\n   assert np.allclose(np.r_[b0,w],W[k,a],atol=1e-7)\n   assert np.allclose(X[ix==k,a]@w+b0,U[ix==k,a],atol=1e-7)\n assert np.array_equal(P,np.concatenate((U[:,:,:,:1]*0,U),-1).argmax(-1))\n x=np.array(base,dtype=int);y=np.array(fin,dtype=int)\n out=dict(roots=len(h),folds=np.bincount(ix),feedback=np.bincount(np.ravel(seen)),menu=8,arms={})\n i,j=np.triu_indices(8,1)\n def dif(a):return a[:,i]-a[:,j]\n for a,key in enumerate('rsd'):\n  A=x.sum(1);F=y[:,:,a].sum(1)\n  inv=dif(A)*dif(F)<0\n  fa=dif(x[:,:16].sum(1));fb=dif(x[:,16:].sum(1))\n  ga=dif(y[:,:16,a].sum(1));gb=dif(y[:,16:,a].sum(1))\n  out['arms'][key]=dict(revisions=int((P[:,a]>0).sum()),direct=A.sum(),chain=F.sum(),\n   rescues=int((~x.astype(bool)&y[:,:,a].astype(bool)).sum()),breaks=int((x.astype(bool)&~y[:,:,a].astype(bool)).sum()),\n   pairs=inv.size,strict_reverse=inv.sum(),both_halves=((fa*ga<0)&(fb*gb<0)&(fa*fb>0)).sum(),\n   top_changes=(A.argmax(1)!=F.argmax(1)).sum(),regret=(F.max(1)-F[np.arange(len(F)),A.argmax(1)]).sum())\n return out\n")
for f in src.glob('*.py'):
 n=f.name.replace('533','534')
 s=f.read_text(encoding='utf8').replace('533','534').replace('16381000000000007','16781000000000007').replace('unified_general_formal_rfl_v532',old.name)
 def sub(a,b):
  global s
  assert a in s,(n,a)
  s=s.replace(a,b)
 if n=='scope534.py':
  sub(" seal('S.seal',['lockScope.json'", " import loop534\n rows,picks=loop534.prepare(train)\n seal('S.seal',['L.seal','L.open','L.fit','L.decisions','lockScope.json'")
  sub(" dump('S.grade'", " loop534.evaluate(rows,picks)\n dump('S.grade'")
  sub("seal('S.finish',[","seal('S.finish',['L.data','L.final',")
 if n=='verifyScope.py':
  sub(" result['labels']=", " from loopcheck import review\n result['loop']=review(plans,ys)\n result['labels']=")
 if n=='train534.py':
  sub("def train(k,shared=False):","""def loop_loss(model,scope,cases,rng):
 xs=[];ms=[];y=[]
 for i in rng.integers(len(cases),size=12):
  m,x,_=scope[0][i];ids,t=cases[i]
  xs.append(x[ids]);ms.append(m);y.append(t['rsd'.index(model.arm)])
 M,Q,Y=[torch.from_numpy(np.stack(a)) for a in (ms,xs,y)]
 s=model(M,Q)[:,:,11];e=s.sigmoid()-Y
 return F.binary_cross_entropy_with_logits(s,Y),(e-e.mean(1,keepdim=True)).square().mean()
def train(k,shared=False):""")
  sub('use_pair=read','cases=raw("L.data");loop_rng=np.random.default_rng(534);lt=[];use_pair=read')
  sub('    L=L+.10*bce','    chain,rel_err=loop_loss(model,scope,cases,loop_rng)\n    L=L+.10*bce+.10*chain+rel_err\n    lt.append((chain.item(),rel_err.item()))')
  sub('row.update(mixed_gap','row.update(loop_steps=len(lt),loop_loss=np.mean(lt,0).tolist(),loop_menus=len(cases),mixed_gap')
 if n=='ledger534.py':
  sub("q['local_steps']==","q['loop_steps']==1250 and q['loop_menus']==read('scope.audit')['loop']['roots'] and q['local_steps']==")
 if n=='onpolicy534.py':
  sub(" return g\ndef collect", "   if phase=='trial':g['arms'][k]['plain']=nomination(out,Q,v['bit'])\n return g\ndef collect")
 if n=='post534.py':
  sub("   j=q.index", "   if prefix.startswith('plain'):\n    sel=dict(sel,**{})\n    sel.update(nomination(sel['out'],sel['q'],g['v']['bit']))\n   j=q.index")
 if n=='ensemble534.py':
  sub("  seal('post.finish',[","  train(rows,y,'plain_');train(rows,y,'plain_typed_',True)\n  seal('post.finish',['plain_post.npz','plain_oof.pkl','plain_typed_post.npz','plain_typed_oof.pkl',")
 if n=='select534.py':
  a=s.index(" with np.load")
  b=s.index(" Path('active').mkdir()")
  s=s[:a]+""" active=dict(np.load('post.npz'));data={};modes={};totals={}
 for prefix in ('plain_',''):
  w=dict(np.load(prefix+'post.npz'));ext=dict(np.load(prefix+'typed_post.npz'))
  for arm in list('rsd')+[a+b for a in 'rsd' for b in ('_none','_all')]:
   changes=[]
   for h,(q,y,_) in zip(plans,grades,strict=True):
    if arm not in h['arms']:continue
    u=h['arms'][arm];assert q==u['q']
    if prefix:u=u['plain']
    v=u['j'];x=u['features']
    score=np.mean(w[arm]@np.r_[1.,x])
    t=np.mean(ext[arm]@np.r_[1.,typed(x)])
    inc=int(sum(y[:,v]==3)-sum(y[:,0]==3))
    changes.append((score>0,t>0,u['raw_gain']>0,inc))
   winner='raw';best=sum(c[-1] for c in changes if c[2])
   for j,kind in enumerate(('calibrated','typed')):
    rej=[c[-1] for c in changes if not c[j]]
    net=sum(c[-1] for c in changes if c[j])
    if rej and sum(rej)<=0 and (net>best or (net==best and winner=='raw')):
     winner=kind;best=net
   if arm not in data or best>totals[arm]:
    data[arm]=winner;totals[arm]=best;modes[arm]='plain' if prefix else 'rank'
    active[arm]=ext[arm] if winner=='typed' else w[arm].copy()
    if winner=='raw':
     active[arm].fill(0);active[arm][:,1:3]=[1.,-1.]
"""+s[b:]
  sub(" put('active/method.json',data)", " put('active/nom.json',modes);print(modes)\n put('active/method.json',data)")
  sub("seal('trial.finish',[","seal('trial.finish',['active/nom.json',")
 if n=='switch534.py':
  sub("def decide(","@lru_cache(None)\ndef modes():\n import json\n return json.loads(Path('active/nom.json').read_bytes()) if Path('active/nom.json').exists() else {}\ndef decide(")
  sub("if Path('rank.npz').is_file()", "if Path('rank.npz').is_file() and modes().get(key)!='plain'")
 if n=='verifyPost.py':
  sub(" j,x=winner(logits,Q,ax,arm)", " plain=Path('active/nom.json').exists() and read('active/nom.json').get(arm)=='plain'\n j,x=winner(logits,Q,ax,None if plain else arm)")
 if n=='progress534.py':
  sub("freeze=['rank.npz'", "freeze=['active/nom.json','rank.npz'")
 if n=='checkChoice.py':
  sub("def verify_typed():","def verify_typed(prefix='typed_'):")
  sub("raw('typed_oof.pkl')","raw(prefix+'oof.pkl')")
  sub("np.load('typed_post.npz') as co","np.load(prefix+'post.npz') as co")
  sub("h['v']['bit'],k,h['r']%4","h['v']['bit'],None if prefix.startswith('plain') else k,h['r']%4")
  sub("aug(x,j,u['q']),","aug(x,j,u['q']) if 'typed' in prefix else x,")
  sub('np.eye(25)','np.eye(X.shape[1])');sub('np.zeros(25)','np.zeros(X.shape[1])')
  sub(" verified=verify_typed()", """ verified={p:verify_typed(p) for p in ('typed_','plain_','plain_typed_')}
 modes=read('active/nom.json')
 def block(prefix):
  results={}""")
  i=s.index(" with np.load('post.npz')");j=s.index(" for suffix in",i)
  c=s[i:j].replace("np.load('post.npz')","np.load(prefix+'post.npz')").replace("np.load('typed_post.npz')","np.load(prefix+'typed_post.npz')").replace("h['v']['bit'],arm)","h['v']['bit'],None if prefix else arm)\n    if prefix:u=dict(u,**u['plain'])").replace('   assert method[arm]==a','   selected=modes[arm]==("plain" if prefix else "rank")\n   if selected:assert method[arm]==a').replace("   assert np.array_equal(active","   if selected:assert np.array_equal(active").replace("ans[arm]=dict(selected=a,","results[arm]=dict(selected=a,best=int(net(a).sum()),")
  s=s[:i]+'\n'.join(' '+line for line in c.splitlines())+"""
  return results
 plain=block('plain_');rank=block('')
 assert set(plain)==set(rank)==set(modes)==set(method)
 for arm in modes:
  mode='plain' if plain[arm]['best']>=rank[arm]['best'] else 'rank'
  assert modes[arm]==mode
  ans[arm]=dict((plain if mode=='plain' else rank)[arm],nomination=mode,alternatives=dict(plain=plain[arm],rank=rank[arm]))
"""+s[j:]
  sub("['trial.finish','trial.audit'","['active/nom.json','trial.finish','trial.audit'")
 compile(s,n,'exec')
 save(dest/n,s)
print('Ready')
