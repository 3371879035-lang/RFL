"""Aggregate frozen readout. No access to training or action generation."""
from pathlib import Path
from collections import Counter
import json,numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def acc(vals):
 c=Counter()
 for v in vals:c.update(v)
 return dict(c)
def main():
 S=j(P/'blind1'/'audited.json')['sources'];PRA=j(P/'practice1'/'audited.json')['sources'];arch=j(P/'archive1'/'exit.json')['workers'];test=acc(z['counts'] for z in S);pn=acc(z['counts'] for z in PRA);old=acc(z['n'] for z in arch)
 N=test['eligible'];roles=list(S[0]['metrics'])
 def combine(k,sub):return acc(z[k].get(sub,{}) for z in S)
 M={a:combine('metrics',a) for a in roles};cmp={}
 for pair in S[0]['pairs']:
  c=combine('pairs',pair);ss=[]
  for z in S:
   s=z['pairs'][pair];ss.append([s['d']/s['n'],s['r']/s['n'],s['n']])
  loo=[[(c[key]-z['pairs'][pair][key])/(N-z['pairs'][pair]['n']) for z in S] for key in ('d','r')]
  c.update(source_means=ss,source_direction=[[sum(s[ix]>1.e-12 for s in ss),sum(s[ix]<-1.e-12 for s in ss),sum(abs(s[ix])<=1.e-12 for s in ss)] for ix in (0,1)],leave_one_source_out=[[min(v),max(v)] for v in loo]);cmp[pair]=c
 st=acc(z['stats'] for z in S);strata={k:combine('strata',k) for k in sorted(set().union(*(z['strata'] for z in S)))};examples={}
 for name in ('help','harm'):
  for z in S:
   if name in z['examples']:examples[name]=z['examples'][name];break
 native={label:acc(z['cost'] for z in rr) for label,rr in [('tuition',PRA),('blind',S)]}
 srcn=j(P/'practice1'/'exit.json')['workers'];blindn=j(P/'blind1'/'exit.json')['workers'];times={name:dict(wall=j(P/f/'exit.json')['wall'],source_seconds=[z['seconds'] for z in j(P/f/'exit.json')['workers']]) for name,f in [('acquisition','practice1'),('fit','fit1'),('blind','blind1')]}
 out=dict(historical=old,new_practice=pn,blind=test,metrics=M,pairs=cmp,mechanism=st,strata=strata,halves={k:combine('wave_halves',k) for k in ('0','1')},examples=examples,physical=native,screen={'tuition':acc(z['screen'] for z in srcn),'blind':acc(z['screen'] for z in blindn)},times=times)
 with (P/'summary.json').open('x',encoding='utf-8') as f:json.dump(out,f,ensure_ascii=False,indent=1)
 label={'cross':'按两种改法的关系学习迁移','self':'同模型，只更新亲试项','common':'仍迁移，但不加新的两项关系特征','sham':'对未试项改用匹配的旧回执','mask':'新先验，不读本次回执','direct3':'新先验，三次直接复试','old_cross':'V409 原历史迁移','old_self':'V409 仅更新亲试项','old_direct3':'V409 三次直接复试','archive_cross':'仅用旧练习学迁移','archive_self':'仅用旧练习学亲试项','cross_count_once':'学迁移，同一整案的诊断读数也计一次（回放）','self_count_once':'仅亲试，同一整案的诊断读数也计一次（回放）'}
 def fmt(a):return f'{a:+.6f}'
 lines=['# V410｜这次试错能否教会模型判断另一种改法？','',f'固定8个热过程仿真来源。V409练习档案 {old["eligible"]:,} 个可调查失败；新实际练习 {pn["ordinary"]:,} 次首局 / {pn["eligible"]:,} 个失败，两类合计 {old["eligible"]+pn["eligible"]:,}。在 {test["ordinary"]:,} 次全新首局中有 {N:,} 个可调查失败，{test["ordinary"]-test["fail"]:,} 次成功不追加诊断。下表按可调查失败平均。效用为相对保留原程序的净终局差，不是绝对分数或成功率。','', '|读取和实试方式|提名有益|实际留用有益 / 有害 / 平|净终局效用|轮换效用|目标达成率|在线试验步数/失败|其他5项价值预测MSE↓|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for a in roles:
  m=M[a];mse=f"{m['mse']/N:.7f}" if 'mse' in m else '—'
  lines.append(f"|{label[a]}|{m['right_nom']}|{m['help']} / {m['harm']} / {m['flat']}|{fmt(m['u']/N)}|{fmt(m['rot']/N)}|{100*m['goal']/N:.2f}%|{m['steps']/N:.2f}|{mse}|")
 lines+=['','所有方法可用三次成对实试（一次=原程序、整案改法、共同参照）；每次盲考的查询/提名/留用按真实回执先后发出并检查，另用8个新扰动检验。轮换在同一根内穷举1诊断、2整案检验、其余5个评分；它降低对一次扰动的依赖，但这168种分配不是168个样本。最后两行只是事前约定的备选留用规则回放，不是新采样。','', '|左组相对于右组|净差|根较好 / 较差 / 相同|换了提名|新提名较好 / 较差|来源正 / 负 / 平|轮换净差|轮换来源正 / 负 / 平|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for k,c in cmp.items():
  l,r=k.split('-');vec=lambda v:'/'.join(map(str,v))
  lines.append(f"|{label[l]} − {label[r]}|{fmt(c['d']/N)}|{c['w']} / {c['l']} / {c['t']}|{c['action']}|{c['nom_better']} / {c['nom_worse']}|{vec(c['source_direction'][0])}|{fmt(c['r']/N)}|{vec(c['source_direction'][1])}|")
 lines+=['','## 迁移本身信息量与实际行动',f'{st["opportunities"]} 个失败在提供的六项中至少一个回访均值有益；{st["allflat"]} 个失败的六项×八次终局差都为零。对还没试过的五项，学习增量 d 的平均预测风险改善 = 2E[d(Y−m0)]−E[d²] = {st["alignment"]/N:.8f} − {st["energy"]/N:.8f} = {(st["alignment"]-st["energy"])/N:.8f}。Y 用8个独立于诊断的扰动枚举两验一考估计。不是预测这次诊断本身，更不是因果归属。匹配的旧回执在 {st["true_sham_diff"]} 根上与真实回执不同。','']
 for key in ('actual_local_only','actual_other','to_probe','from_probe','between_untried'):
  if key not in strata:continue
  c=strata[key];lines.append(f'- {key}：{c["n"]} 根，提名不同 {c["action"]}，实退/进按留用效用为 较好 {c["w"]}/较差 {c["l"]}，其余持平；每该类根净差 {fmt(c["d"]/c["n"])}。')
 for key in ('rot_local_only','rot_other'):
  c=strata[key];lines.append(f'- {key}：在 {c["n"]} 个相关的轮换首回执中，提名不同 {c["action"]}；后续轮换效用较好 {c["rw"]}、较差 {c["rl"]}、其余相同；每首回执净差 {fmt(c["r"]/c["n"])}。')
 lines+=['','actual_local_only 表示诊断实际改变局部状态、但本次终局效用与目标差都为0，其余为 actual_other。后三个行动分层只看改变提名的根：转到亲试项 / 从亲试项转出 / 两个都未试的目标之间改选。以上是描述性分层。','', '## 实际决策轨迹（按来源及顺序的首例，不代表发生率）']
 for nm,e in examples.items():
  lines.append(f"- {nm}：来源 {e['i']}/{e['track']}，根 {e['rt']}。诊断 {e['probe']} → 回执 {e['receipt']}。迁移后提名 {e['full_action']}，两个整案验证效用 {e['full_trials']}；仅亲试项组提名 {e['self_action']}，验证 {e['self_trials']}。两者最后留用策略在8次新回访相对原程序的均值分别 {e['final'][0]:+.3f} / {e['final'][1]:+.3f}。")
 lines+=['','## 物理费用和边界',f'新练习实际 {native["tuition"]["episodes"]:,} 回合 / {native["tuition"]["steps"]:,} 步；盲测及锁定后的对照回访合计 {native["blind"]["episodes"]:,} 回合 / {native["blind"]["steps"]:,} 步。上游筛选另列于 summary.json，不能把这些回合称作独立训练种子。各来源新采样约 {min(times["acquisition"]["source_seconds"])/60:.1f}–{max(times["acquisition"]["source_seconds"])/60:.1f} 分钟；解析读出拟合另计。','历史迁移、亲试项、安慰剂共享同一事前表征与实试预算；量的改进与三次复试的比较同时涉及第一次试验的用途，不是额外给反馈组练习。剂量比较新增经验也改变了采样方式（冻结策略选择问题），不能当作纯时长效应。这里检验的是六种有条件可实施的整案间的参考价值；不是自主发现所有原因、通用迁移、替强化学习排序，或某个损失已经饱和。','']
 with (P/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
 print('\n'.join(lines[:20]))
if __name__=='__main__':main()

