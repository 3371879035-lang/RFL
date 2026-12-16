from pathlib import Path
import json
old=Path('../unified_general_formal_rfl_v532')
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
  assert str(x).startswith("161")
  return x+400000000000000
 return x
for f in ['roots.json','design.json','space_roots.json','extra.json']:save(dest/f,shift(read(src/f)))
save(dest/'old.json',{str(Path('../..')/old.name/k):v for k,v in read(Path('before532.json')).items()})
save(dest/'space_source.json',read(src/'space_source.json'))
save(dest/'choice.json',dict(axis=False,pair=False,resolve=True,bilateral=True,rank=True,unified=True))
locks=json.dumps(read(src/'locks.json')).replace('532','533').replace('before531','before532')
locks=json.loads(locks)
locks['lockE.json']+=['../audit533.py','../build533.py']
save(dest/'locks.json',locks)
for f in ['stageA.md','stageB.md','stageC.md','stageP.md','stagePost.md','probe.md','METHOD.md']:
 save(dest/f,(src/f).read_text(encoding='utf8').replace('532','533'))
p=(old/'PROTOCOL.md').read_text(encoding='utf8').replace('v532','v533').replace('16110–16181','16510–16581').replace('16310–16381','16710–16781')
p+="""
## v533 覆盖全部首改结果（最高优先级）
无冻结先导。E、P供训练支持，先执行。开发全新三复本，继承上列预算、冻结训练及一般迁移，集成后用公开首改回执的已满足维度数0/1/2对同一个线性修订估计器作分层拟合，等价于分层与特征全交互。神经网络训练、损失和更新数不变。O双失后实践一个单修改A，回执完整且有余程可行动时，三臂均扩展到全部状态，含执行序列未变的双失。专门端到端面板与完整在线流使用同一逻辑（禁组合消融除外）。保持部分成功原覆盖；无唯一未修轴的两个边界层以两轴训练得到的基础冗余表等权平均作七槽覆盖，不使用单轴压力方向。菜单一律 A/O/七组B、AB；无唯一已修轴时风险和通过率按两维原顺序输入，保持风险汇总取两轴平均，不因单一成功/失败码强制接受或拒绝。
post=32768、trial=8192，全固定。按层、根模4取三臂各自可用数的最小值，按与结果无关的根哈希等量抽取；保持相同32带。每层独立应用上述七列同菜单中心化提名、18/25列四折校准、三法同源独立持出选型规则，诊断内部摘要仅在原实修层记录。三臂同输入权限约束、同特征形式和选型规则，无合格校准仍回退原始符号。所有决策严格净值>0才修订。T及以后不得重选。
固定A保持、严格见证仍只计原实修子集，端到端仍计所有入场双失。三类分层按RFL实际首改回执描述，非独立因果检验。+1.65pp仅是预期量级，不能代替按本次配对方差、有效比例计算的实际功效。全量开发、功效及正式红线不变。未放行正式不建立正式目录。本协议取代旧附件的历史编号及冲突项。
"""
for d in [Path('.'),dest]:save(d/'PROTOCOL.md',p)
for f in ['audit532.py','axis532.py','explain532.py','chain_boundary.py']:
 s=(old/f).read_text(encoding='utf8').replace('532','533').replace('preserved_nomination_formal_rfl_v531',old.name).replace('before531','before532').replace('==84 and','==662 and').replace('42f232ff90640d8bdf3d39713342fc67c6b1979dd06d06677d288e583e047c3d','999f5d02b6b5207ade5f68ec8b0ce4c5fa86cbec0df6327463174656f4bf24d5')
 save(Path(f.replace('532','533')),s)
keys="['r','s','r_summary','s_summary','d']"
edge="[a+b for a in 'rsd' for b in ('_none','_all')]"
for f in src.glob('*.py'):
 if f.name=='continue532.py':continue
 n=f.name.replace('532','533')
 s=f.read_text(encoding='utf8').replace('532','533').replace('15981000000000007','16381000000000007')
 def sub(a,b):
  global s
  assert a in s,(n,a)
  s=s.replace(a,b)
 if n=='audit533.py':
  sub('preserved_nomination_formal_rfl_v531',old.name)
  sub('bilateral=True,rank=True','bilateral=True,rank=True,unified=True')
 if n=='core533.py':
  sub('class State:',"ENABLED=not Path('replica.json').exists()\nclass State:")
  sub("and self.last['bit'] in (1,2) and self.log[-2]", "and (ENABLED or self.last['bit'] in (1,2)) and self.log[-2]")
  sub("and self.last['executed']!=self.log[-2][1]['executed']", "and (ENABLED or self.last['executed']!=self.log[-2][1]['executed'])")
  sub("orient=1 if v['bit']==2 else -1","orient={1:-1,2:1}.get(v['bit'])")
  sub('np.maximum(0,orient*d).sum()/42','(np.maximum(0,orient*d) if orient else np.abs(d)).sum()/42')
 if n=='coverage533.py':
  sub(" p=counts[str(v['bit'])]",""" if v['bit'] not in (1,2):
  tables=read('coverage.json')['baseline']
  p=(np.array(tables['1'])+tables['2'])/2;old=True
 else:p=counts[str(v['bit'])]""")
 if n=='switch533.py':
  sub("def design(p,axis):","""def keyfor(arm,axis):
 return arm+{0:'_none',3:'_all'}.get(axis,'')
def design(p,axis):
 if axis in (0,3):
  z=p[1:,[5,6,7,8,0,1,2]]
  return z-z.mean(0)""")
  sub("if beta is not None and axis in (1,2):","if beta is not None:")
  sub("x[j,2 if axis==1 else 3]","x[j,2 if axis==1 else 3] if axis in (1,2) else x[j,2:4].mean()")
  sub(" a=nomination(out,Q,axis,", " if axis in (0,3):key=keyfor(name,axis)\n a=nomination(out,Q,axis,")
 if n=='panelT.py':
  sub("retrieve(s,pool) if v['bit'] in (1,2) else np.argsort(-w,kind='stable')[:7].tolist()","retrieve(s,pool)")
  sub(" if s.chain_ready():"," if s.chain_ready() and v['bit'] in (1,2):")
 if n=='onpolicy533.py':
  sub('import nomination,ranks','import nomination,ranks,keyfor')
  sub(" bins={"," expanded=not Path('replica.json').exists() and phase!='cv'\n bins={")
  sub("if v['bit'] in (1,2) and","if expanded or v['bit'] in (1,2) and")
  sub("key=h['r']%4+4*(l!=0)","key=h['r']%4+4*({0:1,3:2}.get(v['bit'],0) if expanded else int(l!=0))")
  sub("range(8 if phase=='cv' else 4)","range(12 if expanded else 8 if phase=='cv' else 4)")
  sub("   out=head(load(name),m,x,short)","   if short and (arm=='d' or v['bit'] in (0,3)):continue\n   k=keyfor(arm+('_summary' if short else ''),v['bit'])\n   out=head(load(name),m,x,short)")
  sub("[arm+('_summary' if short else '')]","[k]")
 if n=='rankfit.py':sub("('r','s','d','r_summary','s_summary')",keys+"+"+edge)
 if n=='post533.py':sub('in '+keys+':','in '+keys+"+("+edge+" if Path('rank.npz').exists() else []):")
 if n=='select533.py':
  sub("for arm in 'rsd':","for arm in list('rsd')+"+edge+":")
  sub("if h['arm']!=arm:continue","if arm not in h['arms']:continue")
 if n=='rankcheck.py':
  sub("in ['r','s','d','r_summary','s_summary']:","in "+keys+"+"+edge+":")
  sub("C=p[1:][:,[5,6,6+v,9-v,v-1,2-v,2]]","C=p[1:][:,[5,6,6+v,9-v,v-1,2-v,2] if v in (1,2) else [5,6,7,8,0,1,2]]")
 if n=='verifyPost.py':
  sub("exists() and ax in (1,2):","exists():")
  sub("z=p[1:][:,[5,6,6+ax,9-ax,ax-1,2-ax,2]]","z=p[1:][:,[5,6,6+ax,9-ax,ax-1,2-ax,2] if ax in (1,2) else [5,6,7,8,0,1,2]]")
  sub("p[j,6+ax]]","p[j,6+ax] if ax in (1,2) else .5*(p[j,7]+p[j,8])]")
  sub("  from rankcheck import check_rank","  keys+="+edge+"\n  from rankcheck import check_rank")
  sub("if k[0]!=arm:continue","if k not in g['arms']:continue")
 if n=='verifyCV.py':
  sub(" count=3"," expanded=tag!='cv' and not Path('replica.json').exists()\n count=3")
  sub("axis=[0,0]","axis=([0]*4 if expanded else [0,0])")
  sub("if v['bit'] in (1,2) and","if expanded or v['bit'] in (1,2) and")
  sub("4*int(l>0)","4*((1,0,0,2)[v['bit']] if expanded else int(l>0))")
  sub("range(8 if count","range(12 if expanded else 8 if count")
  sub("  ix=select7(v['v'],v['pool'],v['score'],tab[str(v['v']['bit'])])[0]","""  bit=v['v']['bit']
  if expanded:
   stem=a+('_none','','','_all')[bit]
   assert set(v['arms'])==({a,a+'_summary'} if bit in (1,2) and a!='d' else {stem})
  if bit in (1,2):t=tab[str(bit)]
  else:
   u=read('coverage.json')['baseline'];t=np.mean([u['1'],u['2']],0)
  ix=select7(v['v'],v['pool'],v['score'],t)[0]""")
  sub("z['axis'][v['v']['bit']-1]","z['axis'][bit if expanded else bit-1]")
 if n=='checkChoice.py':
  sub('in '+keys+':','in '+keys+'+'+edge+':')
  sub("for arm in 'rsd':","for arm in list('rsd')+"+edge+":")
  sub("if h['arm']!=arm:continue","if arm not in h['arms']:continue")
  sub("assert len(set(v['heldout'] for v in ans.values()))==1","for suffix in ('','_none','_all'):assert len({ans[a+suffix]['heldout'] for a in 'rsd'})==1")
 if n=='verifyEnd.py':
  sub('   if partial:\n    pool=',"   if partial or v['bit'] in (0,3):\n    pool=")
  sub("    ix,_=select7(v,pool,b['w'],tab[str(v['bit'])])","""    key=k+('_none','','','_all')[v['bit']]
    if partial:t0=tab[str(v['bit'])]
    else:
     hist=read('coverage.json')['baseline']
     t0=np.mean([hist['1'],hist['2']],axis=0)
    ix,_=select7(v,pool,b['w'],t0)""")
  sub("coef[k],k)","coef[key],key)")
  s=s[:s.index("   else:\n    assert 'pool'")]+"   else:raise AssertionError('inconsistent receipt')\n"+s[s.index('   wins=[];hit=[]'):]
 compile(s,n,'exec')
 save(dest/n,s)
