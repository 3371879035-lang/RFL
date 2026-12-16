"""Human report from audited machine results. No simulator, no retraining."""
from pathlib import Path
import json
D=Path(__file__).resolve().parent
r=json.loads((D/'RESULTS.json').read_bytes());s=[]
def line(x=''):s.append(x)
def f(x,k=1):return '不可估' if x is None else f'{x*k:.4f}'
def ci(x,k=1):return f"{f(x['point'],k)} [{f(x['low'],k)}, {f(x['high'],k)}]"
line('# v470｜空间回执、岔口相对排序与按真实失败成本购买调查');line()
line('**状态：'+('两套正式部署先封存、单次统一开盲已完成。' if r['status']=='FORMAL_COMPLETE' else '开发门未过，按预注册停在阶段0。未运行15分钟正式训练，未使用正式机制/速度根，未产生正式锁或开盲标记。')+'**')
line();line('## 实现与开发证据');line('在候选岔口及来向坐标系中保存经过的出口、终点与是否被抓、最后安全岔口、可见追兵方向和显式不可见掩码；完整原始公共逐帧回执与压缩进网络的表征是两件事。摘要仅保留旧字段，封存只看首题与初始轨迹。共同新带上的出口成对排序；严格两段协同和上游独自预防互斥计数。每个试验带两侧各实际滚动整套程序。')
line('开发门先于结果写入 PROTOCOL.md。每轮64个独立机制开发根，完整真读必须在新带上优于摘要和封存且覆盖至少两个命中根；另在48个独立反事实状态上核验VOI。两门均须通过。同题内每份真实局部修复乘4张新带，未出新方案或未触发都留在分母。')
line('|轮|修复根／回执|真读（协同+预防）|摘要|打乱|封存|各臂分母|机制门|')
line('|---|---:|---:|---:|---:|---:|---:|---|')
for i,a in enumerate(r['development']):
 m=a['mechanism'];line(f"|{i}|{m['eligible_roots']}/{m['eligible']}|{m['full']}（{m['full_synergy']}+{m['full_prevent']}）|{m['summary']}|{m['shuffle']}|{m['sealed']}|{4*m['eligible']}|{'过' if m['mechanism_go'] else '未过'}|")
line();line('|轮/臂|首问/状态数|二问|门控总失败|立即部署总失败|全买可用试探总失败|跳过无净益/跳过有净益|');line('|---|---:|---:|---:|---:|---:|---:|')
for i,a in enumerate(r['development']):
 for role,g in zip(('RFL','普通'),a['gate_validation']):line(f"|{i}/{role}|{g['first_buy']}/{g['n']}|{g['second_buy']}|{g['gated_fail']}|{g['stop_fail']}|{g['always_fail']}|{g['skipped_nonbeneficial']}/{g['skipped_beneficial']}|")
 tr=a['training'];line(f"\n轮{i} 两臂等价共享 {tr['roots']} 个新训练根、{tr['steps_per_arm']:,} 物理步及 {tr['rank_pairs']:,} 个组内排序对，{tr['updates_per_arm']} 次优化更新、{tr['params']} 个参数；联合短训 {tr['seconds']:.1f} 秒。空间接线、原生轨迹等价、预提交和封存检查四根通过。")
line('VOI 对照按同一入场状态、相同剩余物理步数结算，训练标签用实际总失败数而不是效用扣手写费。首问标签包含后续二问的估值，二问/复核也有同一购买门。失败较少不是充分条件：若只因少完成回合或一概不查，不能据此声称更早学会。开发面板不是正式泛化证据。')
if r['status']=='FORMAL_COMPLETE':
 m=r['mechanism'];z=r['learning'];tr=r['formal_fit'];c=m['counts'];line();line(f"## 正式训练与盲测\n联合正式训练 {tr['seconds']:.2f} 秒，中点 {tr['mid']:.2f} 秒，固定终点；每臂 {tr['steps_per_arm']:,} 个等价物理步、{tr['updates_per_arm']:,} 次更新。机制整体{'通过' if m['passed'] else '未通过'}，学习优势整体{'通过' if z['passed'] else '未通过'}。")
 line('### 机制（128独立根，8个同时双侧95%区间）');line('|指标|点估计 [区间]|');line('|---|---:|')
 for k,n,sc in [('brier_backtrack','无受追折返 Brier 频率−模型',1),('brier_close','无近敌 Brier 频率−模型',1),('brier_terminal','存活 Brier 频率−模型',1),('vs_summary','真读−摘要（pp）',100),('vs_sealed','真读−封存（pp）',100),('vs_shuffle','真读−打乱（pp）',100),('withdraw','换局−稳定主动撤回（pp）',100),('gain','撤回后实际部署效用增益',1)]:
  line(f"|{n}|{ci(m['metrics'][k],sc)}|")
 line(f"真实局部修复 {c['eligible']} 个（{c['repair_roots']}根）。原始/校准/频率三路Brier分别为 "+'；'.join(', '.join(f(t) for t in bs) for bs in m['brier'])+'。')
 line('|臂|追加具象出口|严格协同|上游预防|各臂分母|');line('|---|---:|---:|---:|---:|')
 for k in ('full','summary','shuffle','sealed'):line(f"|{k}|{c.get(k+'_routes',0)}|{c.get(k+'_synergy',0)}|{c.get(k+'_prevent',0)}|{4*c['eligible']}|")
 line(f"稳定/改变撤回 {c['A_revoked']}/{c['B_revoked']}，其中保留局部 {c['A_local_kept']}/{c['B_local_kept']}。主动撤回不含路线未能映射或自然未触发。")
 line();line('### 学习（64未筛选自然流，3个同时双侧95%区间）');line('|指标|RFL|普通|普通−RFL [同时区间]|');line('|---|---:|---:|---:|')
 for k,n,field,den,sc in [('steps','第三个连续达标点的步数，未达按12288步','steps',64,1),('early','前3072步总失败/流','early',64,1),('recurrence','换局同类错复发率（%）','repeated',None,100)]:
  u=[a[field]/(den or a['opportunities']) for a in z['arms']];line(f"|{n}|{f(u[0],sc)}|{f(u[1],sc)}|{ci(z['metrics'][k],sc)}|")
 for name,a in zip(('RFL','普通'),z['arms']):
  line(f"{name}：达标 {a['attained']}/64；首问或复核 {a['first_buy']}/512，另买二问 {a['second_buy']}，实际物理步 {a['physical']:,}。前期入场/首问/二问/部署失败分别 {a.get('early_entry_fail',0)}/{a.get('early_probe1_fail',0)}/{a.get('early_probe2_fail',0)}/{a.get('early_deploy_fail',0)}；全预算同顺序 {a.get('entry_fail',0)}/{a.get('probe1_fail',0)}/{a.get('probe2_fail',0)}/{a.get('deploy_fail',0)}。")
else:
 line();line('## 停止线');line('两项要求是交集，不以“一项看起来更好”替代开盲许可。没有正式Brier、正式撤回收益或自然流学习速度可汇报；这些不是零值。保留开发原始数据及门不通过的轮次，不补正式根、不换门槛。')
line();line('## 复核');line('目录内 PROTOCOL.md / METHOD.md / revision1.md 载明门槛、语法和变更。world470.py、spatial470.py、brain470.py、fit470.py、loop470.py、voi470.py、dev470.py、run470.py 为执行流程。保留短训权重、开发承诺/四臂评分、门控的训练/校准/验证反事实账本与指纹。RESULTS.json 有未舍入值。audit470.py 不导入模型或模拟器，在本目录使用指定解释器 -B audit470.py 即可从记录重算；不重新打开未来。')
with (D/'README.md').open('x',encoding='utf8') as ff:ff.write('\n\n'.join(s).replace('|\n\n|','|\n|')+'\n')

