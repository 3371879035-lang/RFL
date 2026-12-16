from audit538 import *
from collections import defaultdict
root=Path("pilot")
T=read(root/"selection.json")["groups"]
vals=defaultdict(lambda:defaultdict(list))
def add(k,v):
 for group in keys:vals[group][k].append(float(v))
for row,disc,dec,c in zip(*(gz(root/(n+'.gz')) for n in ['entry','discovery','decide','confirm']),strict=True):
 expired=all(sum(x)>=4 and sum(y)<=2 for x,y in disc['evidence'])
 held='held' if row['r']%2==0 else 'familiar'
 keys=['all',held]+(['expired',held+'_expired'] if expired else ['rest'])
 full=all(len(q)==8 for q in row['Q'])
 if full:keys+=['full']+(['full_expired'] if expired else [])
 add('old',sum(c['score'][0][0][0]))
 common=set(map(tuple,row['Q'][0]))&set(map(tuple,row['Q'][1]))
 add('n_common',len(common))
 for j,name in enumerate(['local','base']):
  Q=row['Q'][j];sr=c['score'][j]
  A=np.array(sr[0][0]);truth=np.array([sum(y) for y,d in sr]);w=truth-truth[0]
  new=np.array([p[:4]!=row['old'][:4] for p in Q])
  prev=np.array([tuple(q) in common for q in Q])
  pick=disc['pick'][j]
  add(name+'_zero',max(truth)==0)
  add(name+'_any',max(w)>0)
  add(name+'_disc_base',new[pick]);add(name+'_gain',w[pick]);add(name+'_from_new',w[pick]*new[pick])
  add(name+'_exclusive',max(w)-max(w[prev]))
  add(name+'_oracle',max(w))
  if j==0:
   prev_y=w[pick];prev_max=max(w)
  else:
   add('gain',w[pick]-prev_y);add('oracle',max(w)-prev_max)
   add('new_only',max(w)>0 and prev_max==0);add('lost',max(w)==0 and prev_max>0)
   assert np.all([sr[k]==c['score'][0][row['Q'][0].index(q)] for k,q in enumerate(Q) if tuple(q) in common])
   for mask,s in [(new,'rebuilt'),(~new,'retained')]:
    for k in np.flatnonzero(mask)[1 if s=='retained' else 0:]:
     y,d=sr[k];v=np.array(y)-A
     add(s+'_D',sum(d));add(s+'_C',abs(v).sum());add(s+'_U',(v>0).sum())
  for cell in (('00','10') if j==0 else ('01','11')):
   for arm in 'rsd':
    t=cell+arm;nom,fi,p=dec[cell][arm]
    assert nom==0 if len(p)==1 else nom==1+np.argmax([x*z*(2*u-1) for x,z,u in p[1:]])
    assert fi==(nom if p[nom][2]>.5 else 0)
    add(t+'_miss',max(w)>0 and w[nom]<=0);add(t+'_reject_positive',fi==0 and w[nom]>0)
    add(t+'_reject_negative',fi==0 and w[nom]<0);add(t+'_new',new[fi])
    add(t+'_rebuilt',w[fi]*new[fi]);add(t+'_net',w[fi])
    if fi:
     d=sum(sr[fi][1]);y=np.array(sr[fi][0])-A;b=abs(y).sum();x,z,u=p[fi]
     for k,v in [('pd',16*x),('pc',d*z),('pu',b*u),('d',d),('c',b),('u',(y>0).sum())]:add(t+'_'+k,v)
for group,sub in vals.items():
 if group in T:assert sum(sub['gain'])==T[group]['paired']['total']
with open('pilot_support.json','x') as fp:json.dump({k:{s:ci(v) for s,v in q.items()} for k,q in vals.items()},fp,indent=1)
def f(t,k):return int(t[k]['total'])
def ci_pp(z):return '%.3f [%.3f, %.3f]'%tuple(z[k]*100/16 for k in ('mean','lo','hi'))
doc=['# v538 单复本先导复核','', '所有净数相对同一 old，在独立确认带上计算。最大值含现任，使用同带成绩事后选出的上限存在乐观偏差。可救是存在确认带正净值候选；两半正是同一挑战者发现和确认均正，不代表统计显著。D 为动作分歧，C 为逃脱翻转，U 为有利翻转。区间按根配对，为描述性双侧95%，不含训练种子差异。']
for k,t in T.items():
 doc+=['','## '+k+f" · {t['paired']['n']} 根",'','|菜单|含现任槽数|底座不同|发现带最优净增|独立确认净增|同带上限|可救根|两半正|确认获益根|D|C/D %|U/C %|','|---|---|---|---|---|---|---|---|---|---|---|---|']
 for n in ['local','base']:
  fs=[f(t,n+s) for s in ['N','new','discovery','confirm','oracle','possible','both','rescued','D','save','harm']]
  d,u,v=fs[-3:];b=u+v
  doc+=['|'+'|'.join(map(str,[n,*fs[:-2],round(b*100/d,3),round(u*100/b,3)]))+'|']
 doc+=['','重建 − 仅局部，发现选案后确认的逃脱率差（pp）：'+ci_pp(t['paired'])+'。下表仅对比实际模型终选，确认带不参与提名或采纳。','',
 '|配置|臂|提名净增|采纳净增|换案根|正净根|救|坏|选新底座根|新底座净贡献|可救未提中|拒绝正案|','|---|---|---|---|---|---|---|---|---|---|---|']
 for cell in ['00','10','01','11']:
  for arm in 'rsd':
   i=cell+arm
   doc+=['|'+'|'.join(map(str,[cell,arm,*[f(t,i+s) for s in ('nom','gain','revised','rescued','save','harm')],*[int(sum(vals[k][i+'_'+s])) for s in ['new','rebuilt','miss','reject_positive']]]))+'|']
 doc+=['','|臂|在策延续主效应 pp|底座重建主效应 pp|交互差分 pp|11−00 pp|','|---|---|---|---|---|']
 for arm in 'rsd':doc+=['|'+'|'.join([arm,*[ci_pp(t[arm+'_'+s]) for s in ['carry','base','interaction','11vs00']]])+'|']
doc+=['','在策主效应=(11−01+10−00)/2，重建主效应=(11−10+01−00)/2，交互=11−10−01+00。严格失效层仅用两批各8带独立界定；另16带发现，16带确认。实际模型未见这三组带。先导配置选择只读熟悉图；held 不用于调参。']
Path('PILOT_RESULTS.md').write_text('\n'.join(doc),encoding='utf8')