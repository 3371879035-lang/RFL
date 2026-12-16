from learn433 import *
def main():
 z=read(HERE/'result.json');data=read(HERE/'followup.json');co=read(HERE/'coherence.json');p=z['primary'];a=p['arms'];tab=data['table'];N=data['roots'];f=lambda x:f'{x:+.5f}'
 lines=['# V433｜错在多改，还是错在不改？','',f"主要组 {N} 个不同任务的实测结果，不能用一句“要更保守”解释。5次有读数与只看净分不同的选择里，4次跨越「保留原法/采用改法」的边界，1次是A/B互换。后32次中有2次变坏、3次后果不变，没有一次变好。两件坏事方向相反：",'','| 后来知道什么 | 只看净分→听过程读数 | 后32次实测 | 后面的实践能否推翻它 |','|---|---|---|---|']
 tags=['harm','largest_belief_movement']
 for key in tags:
  e=z['examples'][key];r=data['byroot'][str(e['root'])];v=e['held32_net_goal_loss'];acts=r['decision'];t=next((int(t) for t,s in acts.items() if s['acts']['choice']!=acts['0']['acts']['choice']),None)
  label='误采B' if key=='harm' else '误弃A';na=['原法','A','B'];m=e['action'];vv=e['score_only_v'];nv=e['chosen_view']['values'];i=1 if key=='harm' else 0
  consequence=(f"B的目标分量{v[2][1]}，保护损失{v[2][2]}，总净值{v[2][0]}" if key=='harm' else f"A本可减少{abs(v[1][2])}次保护损失（净值+{v[1][0]}）")
  lines.append(f"| {label}，根 {e['root']} | {na[m['masked']]}→{na[m['choice']]}，相对原法的价值预测从 {f(vv[i])} 到 {f(nv[i])} | {consequence} | 用前 {t} 次额外实试后改为{na[acts[str(t)]['acts']['choice']]}，花 {acts[str(t)]['cost']} 步 |")
 lines+=['','相对遮蔽读数，主要组196×32个实际扰动的总目标分量差为0，原有能力损失分量多24，净差−24。相对等成本普通补练，目标分量多4，损失分量多67，净差−63。这里的“损失”是相对于参考策略的能力保留项，不是额外给失败加处罚。若A相对B更有希望，不代表A比原法好；真正的问题往往是当前改法对原法的目标与保留各有什么后果。','','## 增加的是不同的亲自实践，而不是多刷几遍同一历史','',f"这是事后机制检查，不是第二轮前瞻现场。使用同一{N}案原先封存的32次配对数据，依次把最前k次改作追加练习，固定最后16次只作检验。两种模型不再优化权重，仅用新观察的成对净后果继续更新；第一次选的过程证据只计一次。普通补练也得到相同次数、相同步数的真实结果。",'','| 每案额外配对次数 | 196案合计额外环境步 | 自选过读数 | 同网络只看净分 | 普通补练 | 自选相对自己0次，改后更好/更坏/打平 |','|---:|---:|---:|---:|---:|---|']
 for t,a in tab.items():
  c=a['choice'];lines.append(f"| {t} | {c['cost']:,} | {f(c['net'])} | {f(a['masked']['net'])} | {f(a['ordinary']['net'])} | {' / '.join(map(str,c['win_loss_equal']))} |")
 lines+=['','这回答了两个不同的问题：模型能被新实践纠正（两种方向的真错都能改回）；但没有显示它比普通补练更会利用同样的实践。4次后表现好于0次，8次又回落，不能事后挑4次称作最优停止点。现场算的是32次，表中所有档位算同一后16次，不把两种分母混在一起。','','## 数学定位与下一件事','',f"用同一实测权重把「单次成对结果」独立卷积8次，再推导A/平/B的分布，作为与学习所得8次排序头的事后数学对照：两者最高概率判断仅在 {co['modal_disagreement']:.1%} 个主组根上不同。改用这个公式并没有让过程读数变得更有区分力（读取相对遮蔽的对数损失改进分别 {co['read_gain_iid']:+.5f}、{co['read_gain_free']:+.5f}）。这不是独立同分布假设的证明，也没有据此更改现场策略。",'','优先让模型针对实际选择发问：这份改法相对原法会改善哪个结果，又可能破坏哪项已经做对的行为？从真实失败和相近成功中选一个使两种解释产生不同预言的可执行试验；两份预言几乎一样时，承认现有试验不能分辨，不贴原因标签。下一次应在新任务上事先锁定试验选择、实践预算与普通补练基线。不要通过统一调高/调低采用阈值来掩盖一正一反的两类错误，也不把仅仅排序或模仿普通补练称为已经完成强化反馈学习。']
 (HERE/'PRACTICE.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
