"""Descriptive exposure and trigger checks. Read-only with respect to trajectory logs."""
from audit538 import *
from collections import Counter,defaultdict
def practice(folder):
 tab=defaultdict(Counter)
 for p in sorted(folder.glob('practice*.jsonl')):
  with p.open() as f:
   for l in f:
    _,arm,blocks=json.loads(l)
    for i,(x,y) in enumerate(zip(blocks,blocks[1:]),1):
     same=y[2][0][0]==x[1];sw=x[0]!=y[0]
     tab[arm].update(blocks=1,carry=same,switch=sw,carry_switch=sw and same,
        labelled=len(y)>3 and y[3][0]==y[2][0][0],labelled_switch_old=len(y)>3 and y[3][0]==y[2][0][0] and same and sw)
 return tab
folders=[Path('pilot')/x for x in ('00','10','01','11')]+[Path('dev')]
if Path('formal').exists():folders.append(Path('formal'))
log={'train':{p.as_posix():practice(p) for p in folders}}
T=read('pilot_support.json')
rows=[]
for group in ['all','expired','familiar_expired','held_expired']:
 for tag in ['00','10','01','11']:
  for arm in 'rsd':
   m=T[group];name=tag+arm+'_'
   def n(x):return m[name+x]['total']
   z=m[name+'d']['n']
   rows.append([group,tag,arm,z,n('pd')/(16*z),n('d')/(16*z),n('pc')/n('d'),n('c')/n('d'),n('pu')/n('c'),n('u')/n('c')])
log['calibration']=rows
with open('exposure.json','x') as f:json.dump(log,f,indent=2)
with open('EXPOSURE.md','x',encoding='utf8') as f:
 print('# 先导三因子与训练覆盖','', '先导实际换案，不含守 old。各列为预测 → 实测，D 按确认带、C 按行为分歧带、U 按翻转带加权。百分数，非独立统计检验。','', '|层|配置|臂|换案|D|C/D|U/C|','|---|---|---|---|---|---|---|',sep='\n',file=f)
 for group,tag,arm,n,*v in rows:print('|'+ '|'.join([group,tag,arm,str(n)]+['%.2f → %.2f'%(100*x,100*y) for x,y in zip(v[::2],v[1::2])])+'|',file=f)
 print('','## 训练经历','', '跨块第一行动与上一末提交逐字段相等；重置臂在稳定块上可能自然相等。真实切换信息仅来自离线日志，不提供给决策。','', '|训练|臂|跨块|同提交|切换|切换且同提交|','|---|---|---|---|---|---|',sep='\n',file=f)
 for p,t in log['train'].items():
  for arm,v in t.items():print('|'+ '|'.join([p,arm]+[str(v[k]) for k in ['blocks','carry','switch','carry_switch']])+'|',file=f)
