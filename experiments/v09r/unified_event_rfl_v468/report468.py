"""Render from audited JSON only."""
from pathlib import Path
from datetime import datetime,timezone
import json
d=Path(__file__).resolve().parent;r=json.loads((d/'RESULTS.json').read_bytes())
def f(v,m=1):return '不可估' if v is None else f'{v*m:.4f}'
def ci(x,m=1):return f"{f(x['point'],m)} [{f(x['lower'],m)}, {f(x['upper'],m)}]"
s=['# v468 双原生环境正式结果','','两环境已全部先封存、单次开盲，独立文件级重算完成。正差为有利方向；每一轨分开判断机制与学习优势。']
for k,title in [('grid','A：原生追逐'),('dispatch','B：原生 dispatch')]:
 v=r[k];m=v['mechanism'];z=v['speed'];tr=v['training'];b=m['brier_raw_cal_frequency'];ct=m['counts'];dev=v['development'];s+=['','## '+title,'',f"**机制整体：{'通过' if m['passed'] else '未通过'}；学习优势整体：{'通过' if z['passed'] else '未通过'}。**",f"开发门：4根接线，48根独立探针。{dev['roots']}根出现主局部修复，{dev['trials']}个有效回执；每回执4张新带，真读/封存/打乱有效数 {dev['true']}/{dev['sealed']}/{dev['shuffle']}。这是可行性门，不是显著性证据。",'',f"正式联合训练 {tr['seconds']:.2f} 秒，中点 {tr['mid']:.2f} 秒；每网 {tr['params']} 个参数，完全共享 {tr['roots']} 个新训练根、{tr['physical_steps_per_arm']:,} 个真实物理步，等量 {tr['updates_per_arm']:,} 次优化更新。中点不参与选模。", '', '### 机制（128根，7项同时双侧95%区间）','','|指标|点估计 [同时区间]|','|---|---:|']
 names=['防撞' if k=='grid' else '完整性','避免近敌困境' if k=='grid' else '及时性','存活至256步' if k=='grid' else '双达标']
 keys=['brier_event1','brier_event2','brier_terminal','truth_minus_sealed','truth_minus_shuffle','withdraw_BminusA','benefit_after_withdraw']
 for key,label in zip(keys,[*(a+' Brier：频率−校准网络' for a in names),'有效上游核验 真读−封存（pp）','有效上游核验 真读−打乱（pp）','整策主动撤回 改变−稳定（pp）','改变后撤回者实际效用增益']):s.append('|'+label+'|'+ci(m['metrics'][key],100 if key in keys[3:6] else 1)+'|')
 s+=['',f"三路Brier（顺序同表）：原始网络 {', '.join(f(a) for a in b[0])}；校准后 {', '.join(f(a) for a in b[1])}；独立自然流频率基线 {', '.join(f(a) for a in b[2])}。斜率+截距由192个独立校准根估计，不在盲测上调整。",'',f"真实主局部修复 {ct['eligible']} 个试验（{ct['eligible_roots']}根），分母每臂 {ct['eligible']*4} 张新带；发起256个首次配对试验，实际取得完整回执 {ct['completed_bought_pairs']} 个。第一/第二分事件修好但终局仍失败的次数 {ct['wall_or_integrity_repairs']}/{ct['trap_or_timely_repairs']}（可重叠）；真读和打乱第二提案不同 {ct['true_vs_shuffle_different']}/256 次。",'','|读法|严格两段协同|上游独自预防并绕开|有效数|','|---|---:|---:|---:|']
 for key,name in [('true','真读'),('sealed','封存'),('shuffle','打乱')]:
  a=m['chain'][key];ss=a.get('synergy',0);pp=a.get('prevention',0);s.append(f'|{name}|{ss}|{pp}|{ss+pp}|')
 s+=['',f"源整策记忆非空 {ct['with_incumbent']}/128。稳定/改变后的整策撤回 {ct['whole_A']}/{ct['whole_B']} 根，局部撤回 {ct['local_A']}/{ct['local_B']} 项（每根两项目标，去重）。局部差为描述量：{ci(m['local_withdraw_difference_descriptive'],100)} pp（单项区间）。若无改变后整策撤回，收益不可估，不按零收益替代。",'','### 学习流（64条，每条8块，3项同时双侧95%区间）','','|指标|RFL|普通在线|普通−RFL [同时区间]|','|---|---:|---:|---:|']
 for key,a,label,mul in [('restricted_steps','mean_steps','连续三点达标所需步数（截尾）',1),('early_failures','mean_early_failures','前25%失败数/流',1),('same_error','recurrence_rate','换局同类错复发率（%，差为pp）',100)]:
  s.append('|'+label+'|'+f(z['arms'][0][a],mul)+'|'+f(z['arms'][1][a],mul)+'|'+ci(z['metrics'][key],mul)+'|')
 for name,a in zip(('RFL','普通在线'),z['arms']):s.append(f"\n{name}达标 {a['attainment']}/64；真实物理步 {a['paid_steps']:,}，前期失败/完成回合 {a['early_failures']}/{a['early_finished']}，复发/共同机会 {a['recurrences']}/{a['opportunities']}。")
s+=['','## 解释边界','- 无位移是公开受阻指标，近敌困境是公开代理事件，并非模拟器隐藏“真实死角”。预防要求上游单独即可逃脱、经过原故障前的岔口且在步边界未再进入原故障位置；严格协同要求两个单改均未救回终局，两条款组合按上游→下游顺序触发且成功。两者不重计。','- 同一遭遇复核固定地图与初始局面，仅更新物理扰动；不同遭遇使用新起点。网格改变分支同时改地图和追逐模式，不能拆成单一效应。普通基线使用同一套可执行改法、网络容量、交互权限、在线经验记忆及步数，不是旧版 v179 的独立强化学习排行榜。','- 同时区间按独立根/流聚类，不把同根的回执或未来带当成独立个体。罕见事件差为零且区间退化时，不等于总体效应精确为零。未达标按满额截尾，配合达标数解释。原生评分器的未来复制轨迹不喂给策略。','','## 可复核材料','协议/方法：PROTOCOL.md、DEV.md、METHOD.md。训练及统一执行：native468.py、agent468.py、training468.py、loop468.py、dev468.py、run468.py。预冻结、模型正式锁、提交封存、唯一开盲、评分封存依次为 pretrain.json、lock.json、seal.json、open.json、finish.json；全部决策、实际步数、校准及每臂新带评分均保留。','独立审计 audit468.py 不导入模型或物理引擎，逐根重算指标与哈希。用指定解释器 -B audit468.py 可仅复核已有成绩；本地时间戳与哈希不是第三方盲化。RESULTS.json 给出未舍入数值。','UTC 时序：'+' → '.join(datetime.fromtimestamp(t/1e9,timezone.utc).isoformat() for t in r['timestamps_ns'].values())]
with (d/'README.md').open('x',encoding='utf8') as o:o.write('\n'.join(s)+'\n')

