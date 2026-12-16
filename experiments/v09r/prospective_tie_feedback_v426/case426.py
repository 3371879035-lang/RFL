from pathlib import Path
import gzip,json
from diagnose426 import language
P=Path(__file__).resolve().parent;rows=[]
for f in sorted((P/'blind1').glob('verified_*.json.gz')):
 with gzip.open(f,'rt',encoding='utf8') as src:rows+=json.load(src)
eligible=[]
for r in rows:
 d=r['decision'];c=r['forecast'];h=max(range(3),key=c['pr'].__getitem__)
 if r['tie'] and r['stratum']==1 and d['winner'] is not None and h<2 and h!=d['winner'] and d['keep']['full']!=d['keep']['masked']:eligible.append(r)
r=sorted(eligible,key=lambda r:(r['i'],r['w'],r['k'],r['u']))[0];d=r['decision'];c=r['forecast'];w=c['wording'];pct=lambda n:f'{n:.1%}';names=['H1','H2','未定'];orig=max(range(3),key=c['pr'].__getitem__);new=d['winner'];e6,e7=r['obs'][1::2];sumdiff=sum(r['halves'])/32
path=f"blind1/capture/{r['i']}/window_{r['w']}_{r['k']}/chronology.jsonl.gz"
text=['# 一条能复核的完整改判：先预言、再行动、再听反馈','',f"主组中，筛选既反转两个已命名猜想、又改变实际留用的案次，再按固定来源/窗/轨道/到达号取首例。共 {len(eligible)} 个满足条件。此例是解释机制，不用它代替组间效果。来源 {r['i']} / 窗 {r['w']} / {r['k']} / 到达 {r['u']}。",'','**第一试之前实际发出的预测**：',f"- H1：{language(w['H1'])}。",f"- H2：{language(w['H2'])}。","- 未定：四次没有在同一侧达到三次，或缺少可比观测。",f"- 指定观察：{language(w['test'])}",'','|若接下来两次终局均平手|H1成立时|H2成立时|','|---|---:|---:|',f"|第一次有可比观测时，“是”的概率|{pct(c['yes_if_observed'][0])}|{pct(c['yes_if_observed'][1])}|",f"|第一次无可比读数的概率|{pct(1-c['visible_if_tie'][0])}|{pct(1-c['visible_if_tie'][1])}|",f"|若第一读数是“{w['outcomes'][e6]}”，第二读数也如实际“{w['outcomes'][e7]}”的概率|{pct(c['next_given_first_and_two_ties'][0][e6][e7])}|{pct(c['next_given_first_and_two_ties'][1][e6][e7])}|",'',f"**实际实试**：两次结局与原行动打平；两个过程读数分别是“{w['outcomes'][e6]}”“{w['outcomes'][e7]}”。只知道双平而未读过程时，H1/H2/未定为 {', '.join(pct(x) for x in c['pr'])}；读完变为 {', '.join(pct(x) for x in d['posterior'])}，从 {names[orig]} 转向 {names[new]}。不把两张相关回执假作独立相乘。",f"**实际行动**：目标整套相对原行动的预测 {d['old']:+.6f} → {d['full']:+.6f}，从{'留目标' if d['keep']['masked'] else '留原行动'}改为{'留目标' if d['keep']['full'] else '留原行动'}。普通补练同案{'留目标' if d['keep']['ordinary'] else '留原行动'}。",'',f"**之后才做的复验**：四次过程计数（达到H1所述变化、可见但未达到、不可见）为 {r['shadow_counts']}，归为 {names[r['check_H']]}。另32次配对未来效用平均 {sumdiff:+.6f}，前后16次均值 {r['halves'][0]/16:+.6f} 和 {r['halves'][1]/16:+.6f}。过程判断对了，不能据此说留用带来了净收益。",'',f"[本案原始有序记录]({path})：首次实试前封存位置 {r['issue_line']}；第一次过程反馈 {r['first_line']}；第二次反馈 {r['second_line']}；行动锁定 {r['seal_line']}；之后才有四次复验与未来评估。数字是原记录定位序号。"]
(P/'CASE.md').write_text('\n'.join(text)+'\n',encoding='utf8')
