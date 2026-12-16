from pathlib import Path
from datetime import datetime,timezone
import json
D=Path(__file__).resolve().parent
def read(p):return json.loads((D/p).read_bytes())
r=read('RESULTS.json');out=[]
def line(a=''):out.append(a)
def f(x,s=1):return '不可估' if x is None else f'{s*x:.4f}'
def ci(x,s=1):return f"{f(x['point'],s)} [{f(x['lower'],s)}, {f(x['upper'],s)}]"
line('# v469｜具象岔口 RFL：冻结结果');line()
line('本轮从已经会避墙的控制器出发。主局部事件是**可见追兵八格内，重返最近五帧所在格**，不是撞墙；只有在未早于原事件结束的前提下，清除这个事件但仍被抓，才算真实局部修复。终局为原生存活256步；没有缩短期限。')
line();line('## 开发门');line('各轮均为48个新根、同一回执的四张新运动扰动带。固定出口上限是事后为每份回执选一条最好的完整规则，而非逐带挑赢家。');line('|开发轮|修复根/回执|固定新语法|逐带新语法|同起点同事件旧语法|真读/封存/打乱命中|门|');line('|---|---:|---:|---:|---:|---:|---|')
for i,z in enumerate(r['development']):
 n=z['den'];line(f"|{i}|{z['eligible_roots']}/{z['eligible']}|{z['fixed']}/{n} ({100*z['fixed']/max(1,n):.2f}%)|{z['per_tape']}/{n}|{z['legacy_fixed']}/{n}|{z['true']}/{z['sealed']}/{z['shuffle']}|{'通过' if z['passed'] else '未过'}|")
line('门为至少8个独立局部修复根、固定新语法上限≥7.5%、短训真读命中>0且多于封存。3.77%是旧实验在不同起点及不同失败事件下的历史值，不是本轮同分布统计对照。每轮四根接线检查原生逐帧等价、真实具象出口多步保持、读前一致及封存不可见。阶段0所有根与未过轮次均保留。')
if r['status']!='FORMAL_COMPLETE':
 line();line('**停止在开发阶段。没有正式训练、没有正式部署封存或开盲，不能声称机制或学习优势通过。** 阶段0的事后上限不属于网络能力。')
else:
 m=r['mechanism'];s=r['learning'];t=r['training'];c=m['counts']
 line();line(f"**正式单次开盲完成。机制整体：{'通过' if m['passed'] else '未通过'}；学习优势整体：{'通过' if s['passed'] else '未通过'}。**")
 line(f"两个模型各 {t['params']:,} 参数，相同训练根、回执与优化批次；正式训练 {t['seconds']:.2f} 秒，首个跨中点回合 {t['mid']:.2f} 秒；{t['roots']:,} 根，等价每臂 {t['steps_per_arm']:,} 原生物理步、{t['updates_per_arm']:,} 次更新（同一物理数据不冒充两份独立信息）。预先指定终点模型；128个独立自然校准根拟合斜率+截距。")
 line();line('## 机制｜128根');line('正值有利，以下为7项同时双侧95%区间。');line('|预注册比较|差值 [区间]|');line('|---|---:|')
 for k,n,v in [('brier_backtrack','无受追折返 Brier：频率−网络',1),('brier_close','无近距离追兵 Brier：频率−网络',1),('brier_survival','存活 Brier：频率−网络',1),('over_seal','有效上游改查 真读−封存（pp）',100),('over_shuffle','有效上游改查 真读−打乱（pp）',100),('route_BminusA','路线主动撤回 改变−稳定（pp）',100),('B_gain','改变后撤回的实际部署效用增益',1)]:
  line('|'+n+'|'+ci(m['metrics'][k],v)+'|')
 line(f"首案程序计数：{dict(m['first_locals'])}。首轮完整付费配对 {c['complete_trials']}/256。真实局部修复 {c['partial_trials']} 个（{c['partial_roots']}根）；每臂新带分母 {4*c['partial_trials']}，不追加或不触发不删。")
 line('|读法|选择具象出口的修复回执数|严格两段协同|上游单独预防|');line('|---|---:|---:|---:|')
 for arm,n in [('true','真读'),('sealed','封存'),('shuffle','打乱')]:line(f"|{n}|{c.get(arm+'_addressed',0)}|{c.get(arm+'_synergy',0)}|{c.get(arm+'_prevention',0)}|")
 line(f"真读与打乱二提不同 {c['changed']}/256 次。源整策有具象路线 {c['source_addressed']}/128 根；能重定位原路线的稳定/改变入口 {c['A_mapped']}/{c['B_mapped']}；付费调查 {c['A_bought']}/{c['B_bought']}；实际主动撤回 {c['A_revoked']}/{c['B_revoked']}，其中保持原局部避障控制器 {c['A_kept_local']}/{c['B_kept_local']}。自然不再触发或地址无法匹配不是主动撤回。")
 line('原始网络 / 独立校准后 / 频率基线三路 Brier：'+'；'.join(', '.join(f(x) for x in a) for a in m['brier_raw_cal_freq'])+'。')
 line();line('## 学习｜64条未筛选自然流');line('8×1536步，每臂同预算，换局同时改变地图及追逐模式。普通−RFL，正值有利，三项同时双侧95%区间。');line('|指标|RFL|普通|差值 [区间]|');line('|---|---:|---:|---:|')
 for k,n,a,sc in [('steps','第三个连续达标点所需步数（截尾）','mean_steps',1),('early','前3072步失败数/流','mean_early',1),('recurrence','同类机会复发率（%，差为pp）','rate',100)]:line('|'+n+'|'+f(s['arms'][0][a],sc)+'|'+f(s['arms'][1][a],sc)+'|'+ci(s['metrics'][k],sc)+'|')
 for lab,a in zip(('RFL','普通在线'),s['arms']):line(f"{lab}：达标 {a['reached']}/64，未达按12288步截尾；前期失败/已完回合 {a['early_failed']}/{a['early_finished']}；换局复发/公开机会 {a['repeated']}/{a['opp']}；总物理步 {a['paid_steps']:,}。")
 line('时序 UTC：预训练冻结→正式锁→两套提交封存→单次开盲→评分封存：'+' → '.join(datetime.fromtimestamp(v/1e9,timezone.utc).isoformat() for v in r['timestamps_ns'])+'。')
line();line('## 解释与复核');line('自然起点与自然流评估不以事后反转、可救性或成功筛根。重复带固定初始场景、改变原生怪物运动随机性；不同遭遇有新起点。预防要求上游单独成功且绕开原故障位置；两段协同要求两个单改均失败、上游真实先触发且组合成功。局部与整策记忆可分别更新；采用、复核与失败试探实打实计费。两臂在线学习是经验更新，不是盲测内神经网络反传。小分母和零宽区间不等于总体真实效应精确等于零。')
line('PROTOCOL.md、METHOD.md 及 revision*.md 为方法和各次开发改动；代码为 world469.py、brain469.py、loop469.py、fit469.py、short469.py、dev469.py、run469.py、audit469.py 和 report469.py。所有新增文件仅在本目录；原地图与原生源码只读。独立审计从记录重算上限、各臂分子分母、同时区间与哈希，不导入策略或物理模拟器。使用指定 Python 加 -B 运行 audit469.py 可仅复核，不开未来。RESULTS.json 为未舍入结果。')
with (D/'README.md').open('x',encoding='utf8') as f0:f0.write('\n\n'.join(out).replace('|\n\n|','|\n|')+'\n')

