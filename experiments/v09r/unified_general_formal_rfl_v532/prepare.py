from pathlib import Path
import json,hashlib,shutil
src=Path('../code2_resolve_formal_rfl_v530/dev')
old=Path('../preserved_nomination_formal_rfl_v531')
dest=Path('dev');dest.mkdir()
def write(n,s):
 (dest/n).open('x',encoding='utf8',newline='\n').write(s if isinstance(s,str) else json.dumps(s,indent=1,ensure_ascii=False))
def read(f):return json.loads(f.read_bytes())
def shift(x):
 if isinstance(x,list):return [shift(k) for k in x]
 if isinstance(x,dict):return {k:shift(v) for k,v in x.items()}
 if x>10**15:
  assert str(x).startswith("153")
  return x+800000000000000
 return x
for f in ['roots.json','design.json','space_roots.json','extra.json']:write(f,shift(read(src/f)))
write('old.json',{str(Path('../..')/old.name/k):v for k,v in read(Path('before531.json')).items()})
write('space_source.json',read(src/'space_source.json'))
write('choice.json',dict(axis=False,pair=False,resolve=True,bilateral=True,rank=True))
locks=read(src/'locks.json')
e=locks['lockE.json']
e.remove('pilot.done');e.remove('PILOT.md')
e.extend(['rankfit.py','rankcheck.py','../before531.json','../PROTOCOL.md'])
write('locks.json',json.dumps(locks,indent=1).replace('530','532'))
for f in ['stageA.md','stageB.md','stageC.md','stageP.md','stagePost.md','probe.md','METHOD.md']:
 write(f,(src/f).read_text(encoding='utf8').replace('530','532'))
p=(src/'PROTOCOL.md').read_text(encoding='utf8').split('## v530 先导')[0].replace('v530','v532').replace('15310–15381','16110–16181').replace('15510–15581','16310–16381').replace('冻结 v526 配方，除本版先导锁定项。','本版不设冻结权重先导。').replace('q*严格从冻结原始救回减破坏最大值提名','q*从菜单中心化修正的净救回预测最大值提名')
p+="""
## v532 新增条款（优先于旧版方法附件）
不导入任何历史权重、校准池或评测数据。E、P按既有数据依赖在训练前执行（P为共享训练支持）；开发训练、集成选型后依次T、0A、0B、0C。所有根按整数精确存储。正式仅当全部门通过才建立独立更高号段和正式锁。首次运行采用从0计局内时刻的审计修正。所有开发与正式门不变，未过立即停止；不消费后续面板。
三臂统一沿用FIFO、11_gen、A和AB稠密对齐、方案A、多首改在策二段训练。每臂3×240496参数，3×1024全新流，3×(400+800+1250+360)神经更新，线上不付费。所有采样、反事实及实际部署用同一 State.menu；部分通过时按公开未达维度调用其现有编辑词表（两方向相同规则），余程≥5且长度0或2时补齐至多5个未试尾槽，长度1沿原定向规则，保留现任、回滚、已实践项；专门二段保持覆盖七槽。具体条件词表是 dispatch 接口，不主张已跨域。
按 v531 实现，在神经训练之后，对三复本集成执行同菜单保持性重排。旧单复本中间温度校准照常；不改变网络训练目标。post 预先封存全部15挑战者及原始分数，32张训练带仅用于训练；以菜单中心化特征（5、6、已修轴/未修轴风险、已修轴/未修轴通过率、双达标率）拟合菜单中心化的真实净收益差减原始净预测，标准化岭惩罚0.05。按根号模4折外提名，原三法用折外提名及修正后的竞争间隔与分散度。原始正号仍以选中者的原5减6。trial和实际决策取四折平均系数，独立持出自动三选一后不得重选。不把post的嵌套标签当泛化证据。附带内部摘要仅作诊断。普通及独立摘要分臂同算法。公开模型输出不能读取隐藏机制、评分带和错配分支。原始同码复发点胜硬门保持。
"""
Path('PROTOCOL.md').open('x',encoding='utf8',newline='\n').write(p)
write('PROTOCOL.md',p)
for name in ['rankfit.py','rankcheck.py']:shutil.copyfile(name,dest/name)
for f in src.glob('*.py'):
 if 'Tick' in f.name or f.name=='resume530.py':continue
 name=f.name
 if name in ('verifyA.py','checkA530.py'):f=src/('verifyTick.py' if name=='verifyA.py' else 'checkTick.py')
 s=f.read_text(encoding='utf8').replace('530','532').replace('15181000000000007','15981000000000007')
 if name=='audit530.py':
  s=s.replace(";check('pilot.done')","").replace('../../axis_scope_formal_rfl_v529','../../preserved_nomination_formal_rfl_v531').replace('resolve=True','resolve=True,bilateral=True,rank=True')
 if name=='core530.py':
  h=(old/'general531.py').read_text(encoding='utf8')
  s=s[:s.index('def extra(')]+h[h.index('def partial_edits'):h.index('class General')]+s[s.index('class State:'):]
  s=s[:s.index(' def menu(self)')]+h[h.index(' def menu(self)'):h.index(' def choose(self)')]+s[s.index(' def stats(self,q)'):]
 if name=='switch530.py':
  s=s.replace('def nomination(raw,Q,axis):',"""from pathlib import Path
def design(p,axis):
 z=p[1:,[5,6,6+axis,9-axis,axis-1,2-axis,2]]
 return z-z.mean(0)
@lru_cache(None)
def ranks():return dict(np.load('rank.npz'))
def nomination(raw,Q,axis,beta=None):""").replace(' ids=1+',""" if beta is not None and axis in (1,2):gain[1:]+=design(p,axis)@beta
 ids=1+""").replace("raw_gain=float(gain[j])","raw_gain=float(x[j,0]-x[j,1])").replace(' a=nomination(out,Q,axis)\n','').replace(" x=a['features'];"," a=nomination(out,Q,axis,ranks()[key].mean(0) if Path('rank.npz').is_file() else None)\n x=a['features'];")
 if name=='onpolicy530.py':
  s=s.replace('import nomination','import nomination,ranks').replace("**nomination(out,Q,v['bit'])","**nomination(out,Q,v['bit'],ranks()[arm+('_summary' if short else '')].mean(0) if phase=='trial' else None)")
 if name=='ensemble530.py':
  s=s.replace("dump('post.grade',y);train(rows,y)","dump('post.grade',y)\n  from rankfit import fit_rank\n  fit_rank(rows,y);train(rows,y)").replace("['post.open','post.grade'","['rank.npz','post.open','post.grade'")
 if name=='progress530.py':
  s=s.replace("freeze=['post.lock'","freeze=['rank.npz','rank.audit','post.lock'")
 if name=='verifyPost.py':
  s=s.replace('def winner(logits,menu,ax):',"""from pathlib import Path
from functools import lru_cache
@lru_cache(None)
def co():return dict(np.load('rank.npz'))
def winner(logits,menu,ax,arm=None,fold=None):""").replace(" j=int(1+score", """ if arm and Path('rank.npz').exists() and ax in (1,2):
  z=p[1:][:,[5,6,6+ax,9-ax,ax-1,2-ax,2]]
  w=co()[arm]
  score[1:]+=(z-z.mean(0))@(w.mean(0) if fold is None else w[fold])
 j=int(1+score""").replace('Q,ax,coef):','Q,ax,coef,arm):').replace('winner(logits,Q,ax)','winner(logits,Q,ax,arm)').replace(" rows={k:[] for k in keys}"," if 'trial' in m:\n  from rankcheck import check_rank\n  check_rank(plans,labels)\n rows={k:[] for k in keys}").replace("   col=Q.index", "   if 'trial' in m:j,x=winner(cand['out'],menu,g['v']['bit'],k,g['r']%4)\n   col=Q.index")
  for a in 'rsd':s=s.replace("ax,coef['%s'])"%a,"ax,coef['%s'],'%s')"%(a,a))
 if name=='checkChoice.py':
  s=s.replace("winner(u['out'],u['q'],h['v']['bit'])","winner(u['out'],u['q'],h['v']['bit'],k,h['r']%4)").replace("winner(u['out'],q,h['v']['bit'])","winner(u['out'],q,h['v']['bit'],arm)")
 if name=='verifyEnd.py':s=s.replace('coef[k])','coef[k],k)')
 compile(s,name,'exec')
 write(name.replace('530','532'),s)
