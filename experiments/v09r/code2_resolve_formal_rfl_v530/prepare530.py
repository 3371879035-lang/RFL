from pathlib import Path
import hashlib,json,re
from stats528 import check,sha,read
old=Path('../axis_scope_formal_rfl_v529');dev=Path('dev')
assert check('audit.lock')<read('pilot.open')['time']
assert read('pilot.json')['decision']=='ADVANCE' and all(read('pilot.json')['gates'].values())
dev.mkdir()
def write(name,data):
 (dev/name).open('x',encoding='utf8',newline='\n').write(data if isinstance(data,str) else json.dumps(data,indent=1))
def fix(s):
 return s.replace('529','530').replace('14781000000000007','15181000000000007').replace('1491','1531').replace('1492','1532').replace('1493','1533').replace('1494','1534').replace('1495','1535').replace('1496','1536').replace('1497','1537').replace('1498','1538').replace('15110','15510').replace('15181–','15581–')
for f in ['roots.json','design.json','space_roots.json','extra.json']:
 def shift(x):
  if isinstance(x,list):return [shift(k) for k in x]
  if isinstance(x,dict):return {k:shift(v) for k,v in x.items()}
  if x>10**15:
   assert str(x).startswith('149')
   return x+400000000000000
  return x
 write(f,shift(read(old/f)))
write('space_source.json',{'..\\'+k:v for k,v in read(old/'space_source.json').items()})
write('old.json',{str(Path('../..')/old.name/k):h for k,h in read('before529.json').items()})
write('choice.json',dict(axis=False,pair=False,resolve=True))
write('pilot.done',dict(time=__import__('time').time(),files={'../'+f:sha(f) for f in ['pilot.json','pilot.finish','audit.lock','pilot.lock','pilot.open','pilot.seal','PILOT.md','before529.json','resolve530.py','diag530.py','audit530.py','prepare530.py']}))
write('PILOT.md',Path('PILOT.md').read_text(encoding='utf8'))
for f in ['stageA.md','stageB.md','stageC.md','stageP.md','stagePost.md','probe.md','METHOD.md']:
 write(f,fix((old/f).read_text(encoding='utf8')))
p=fix((old/'PROTOCOL.md').read_text(encoding='utf8').split('## v529 独立先导')[0]).replace('15181更高','15581更高')
p+="""
## v530 先导后唯一方法（冲突以本节为准）
先导完成后只启用 resolve530 的尾槽定向候选（在 core530.State.menu 直接复现）。所有训练、反事实续跑及实际行动三臂同等启用；候选仅依公开反馈生成。余程≥5，普通回合码2且现任长度0或2时，以至多五个未试定向编辑候选替换同等数目未试尾槽；单条件、专用七槽、保持与回滚、评分保护与训练损失不变。原 FIFO，原 scope_bce，无一般迁移校准，无付费实践。三臂3×240496参数，3×1024全新训练流，3×(400+800+1250+360)更新。在每复本的采样、续跑和在线部署均由同一 State.menu 生成。先导冻结权重只留在父目录，不拷入开发或正式子目录。先导显著不证明开发复现；升级判据只用于先导，正式功效和所有开发门均不变。迁移评分501–524。程序与预注册先锁定；正式仅功效放行后另行锁定并完整重新训练，全体行动先封存再统一开分一次。所有 ROOT 按整数精确存取。
"""
write('PROTOCOL.md',p)
Path('PROTOCOL.md').open('x',encoding='utf8',newline='\n').write(p)
for f in old.glob('*.py'):
 s=f.read_text(encoding='utf8').replace('529','530').replace('14781000000000007','15181000000000007')
 if f.name=='core529.py':
  h=Path('diag530.py').read_text().split('def sample')[0].split('def extra')[1]
  s=s.replace('class State:', 'def extra'+h+'class State:').replace(' def menu(self):',' def base_menu(self):')
  menu=Path('resolve530.py').read_text().split('class Resolve(State):')[1].replace('super().menu()', 'self.base_menu()')
  s=s.replace(' def stats(self,q):',menu+' def stats(self,q):')
 if f.name=='audit529.py':
  s=s.replace("dict(pair=read('scope/result.json')['pair'],axis=read('mem/memory.json')['axis'])","dict(axis=False,pair=False,resolve=True)").replace('../factorial_confirmed_rfl_v528','../../axis_scope_formal_rfl_v529')
 if f.name=='space529.py':s=s.replace("D.parent/'centered","D.parent.parent/'centered")
 if f.name=='launch529.py':s=s.replace('time.sleep(300)','time.sleep(120)')
 compile(s,f.name,'exec')
 write(f.name.replace('529','530'),s)
write('auto530.py',"""from plant530 import *
from run530 import go
if __name__=='__main__':
 go('launch530.py')
 if not Path('RESULTS.json').exists():go('progress530.py')
 if not Path('RESULTS.json').exists():go('complete530.py')
 print(time.ctime(),read('RESULTS.json')['decision'] if Path('RESULTS.json').exists() else 'CHECK_POWER')
""")
locks=json.loads((old/'locks.json').read_text().replace('529','530'))
locks['lockE.json']+=['auto530.py']
assert all((dev/f).exists() for f in locks['lockE.json'])
write('locks.json',locks)
import os
os.chdir(dev)
check('pilot.done')
for f,h in read('space_source.json').items():assert sha(f)==h
assert set(read('old.json'))==set(str(f) for f in Path('../../axis_scope_formal_rfl_v529').rglob('*') if f.is_file())
print('DEV',read('roots.json')['E'][0])
