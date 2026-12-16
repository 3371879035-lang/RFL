"""Create the human-readable report from audited counts; no training and no simulator."""
from pathlib import Path
from collections import Counter
from statistics import mean
import sys,json
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def total(src,*keys):
 c=Counter()
 for v in src:
  for k in keys:v=v[k]
  c.update(v)
 return c
def sides(x):return f"{sum(v>1e-12 for v in x)} / {sum(v< -1e-12 for v in x)} / {sum(abs(v)<=1e-12 for v in x)}"
names=dict(learned='从整次实试后果学提问',decision_value='解析决策价值',information='只求区分历史',uniform='六项随机提问',mask_receipt='同一提问但不读该回执',direct_repeat='直接复试、用足三次实测',legacy4='旧提名固定复试（原4项）',legacy6='旧提名固定复试（同6项）',parent_constant='V408b 同类历史常数策略',self_only='只更新所试操作的判断',exact_random='六项均匀随机的精确均值',open_value='全部合法操作中选决策价值',six_value='六项内选决策价值',open_info='全部合法操作中选信息量',six_info='六项内选信息量',open_uniform='全部合法操作随机提问',direct3='直接复试、用足三次实测',mask_open='开放提问，但不用其回执',self_open='开放提问，只更新所试项')
def txt(s):return '\n'.join(s)+'\n'
def main():
 A,B,O=[P/x for x in sys.argv[1:4]];out=P/sys.argv[4];ar=j(A/'audited.json')['sources'];r=j(B/'audited.json')['sources'];rot=j(B/'rotation.json')['sources'];op=j(O/'audited.json')['sources'];a=total(ar,'n');t=total(r,'counts','trial');b=total(r,'counts','blind');oroot=total(op,'n');n=b['eligible'];on=oroot['eligible'];d=total(r,'detail');co=total(rot,'cross');room=total(op,'room');dur=[v['training_seconds']+w['seconds']['trial'] for v,w in zip(ar,r)];sv=total(r,'options','trial')
 lines=['# V409｜一次试验有没有帮助模型判断下一步该做什么？','', '热过程本地仿真，8个既有来源、每源U/T两条相关经历线。所有方案先运行同一普通程序B；成功不追加失败诊断。新模型使用真实失败经历的不同干预后果作参考，并不获取模拟器的隐藏原因。统计量以调查根计，下面的回访和虚拟重复分配都不是独立样本。','',
 f"**训练**：每来源A+B两段实际采样与拟合 {min(dur)/60:.2f}–{max(dur)/60:.2f} 分钟。A段 {a['ordinary']:,} 个首局/{a['eligible']:,} 个可调查失败，学公开轨迹/候选操作到可观察回执及验收后收益，并积累整组经历。每项用3次与4次互不重叠的新扰动分别记回执和估值。B段另 {t['ordinary']:,} 个首局/{t['eligible']:,} 个可调查失败，每个都实跑六种选择第一问题的分支，只有 {sv['different_future']:,} 个根上不同问题导致的最终留用效用不同；从这些分支结果（含零差的根）学习问什么。历史模型和提问器分别冻结后盲考。", '',
 f"**真实在线盲考**：{b['ordinary']:,} 个新首局，{n:,} 个进入调查，{b['ordinary']-b['failed']:,} 个成功无调查。一个行动者有3次试验机会（每次原程序/改法/参照，共9回合）；自己的查询结果只供本方案下一次决定使用。最后独立的8个扰动才用于给留用方案计分。相同根的多个方案共享实物仿真，但不共享彼此的现场信息。", '',
 '|策略|提名有益|留用有益 / 有害 / 净平|每调查根最终效用增量 vs B|调查后的目标达成率|在线步数/根|','|---|---:|---:|---:|---:|---:|']
 for name in r[0]['roles']:
  v=total(r,'roles',name);lines.append(f"|{names[name]}|{v['first_positive']}|{v['help']} / {v['harm']} / {v['kept_tie']}|{v['gain']/n:+.6f}|{v['goal']/n:.2%}|{v['steps']/n:.2f}|")
 lines+=['','|学提问减相应对照|每根增量差|较好 / 较差 / 同|8来源正 / 负 / 同|奇数4 / 偶数4种回访|','|---|---:|---:|---:|---:|']
 for key in r[0]['pairs']:
  v=total(r,'pairs',key);other=key.split('-')[1];lines.append(f"|对 {names[other]}|{v['sum']/n:+.6f}|{v['win']} / {v['loss']} / {v['tie']}|{sides([w['pairs'][key]['sum'] for w in r])}|{v['odd']/n:+.6f} / {v['even']/n:+.6f}|")
 lines+=['','## 它是在问问题，还是只换了一个要试的选项？','',f"四个旧候选至少一个在8次回访中净有益的调查有 {d['positive4']} 个；六项共有 {d['positive6']} 个，新增两个自由度合计覆盖了 {d['positive6']-d['positive4']} 个原先没有正候选的失败。{d['all_6_tapes_terminal_zero']} 个失败全部6×8次终局效用差都为零，其中 {d['local_move_when_all_zero']} 个仍有至少一个操作改变可见局部状态。不能说没列出的其他操作也无效。", '',
 f"有 {d['has_competing_examples']} 个任务，在行动前就能从相似历史中找到建议不同下一步的例子。影子观察者把六个潜在查询都跑了，{d['future_diff_nom']} 次失败的后续提名会随查询结果而变；真正连最后的独立回访效用都因选择哪个问题而不同的只有 {d['any_better_query']} 根。在后者中后效提问选中并列或唯一最优 {d['learned_best_when_decisive']} 次、互信息 {d['mi_best_when_decisive']} 次。这是按一组实际诊断和两次验收计算，不是真因标签。", '',
 '|同一读取器的提问方式|收到本局回执后换提名|新提名更好 / 更差（在8次未来当中）|平均历史权重变动 TV|其余5项未试回执 Brier：看之前→之后 ↓|','|---|---:|---:|---:|---:|']
 for name in ('learned','decision_value','information','uniform'):
  v=total(r,'roles',name);lines.append(f"|{names[name]}|{v['change']}|{v['nom_better']} / {v['nom_worse']}|{v['shift']/n:.3f}|{v['prior_brier']/n:.5f} → {v['post_brier']/n:.5f}|")
 assert sum(d[a] for a in ('positive_but_no_query_nominates_it','some_query_nominates_good_but_no_acceptance','good_branch_exists_but_question_missed','good_branch_selected'))==d['positive6']
 lines+=['',f"**有用改法是在哪一步丢掉的？** 在有正候选的 {d['positive6']} 个根中：① 当前读取器对六种诊断所得到的实际回执，哪一种都不会引它提名正候选：{d['positive_but_no_query_nominates_it']}；② 有查询能引它提名正候选，但没有正候选通过本次两场验收：{d['some_query_nominates_good_but_no_acceptance']}；③ 有查询最终能留下正候选，但学到的提问没走那条：{d['good_branch_exists_but_question_missed']}；④ 提问、提名、留用均成功：{d['good_branch_selected']}。四类互斥、相加等于机会根；这是对这次实跑分支的事后定位，不是任务失败的责任比例。"]
 dv=total(r,'dose','level');lines+=['','## 训练后效提问器的剂量（A段记忆完全相同）','',f"逐源只用B段0波 / 前半完整波 / 全部波，真实候选分支和盲根不变，最终平均效用增量分别 {dv['zero']/n:+.6f} / {dv['half']/n:+.6f} / {dv['full']/n:+.6f}。半程到全程改变提问 {dv['changed_half_full']} 次，后果较好/较差/相同 {total(r,'dose','full-half')['win']} / {total(r,'dose','full-half')['loss']} / {total(r,'dose','full-half')['tie']}。不是完整训练的收敛曲线，也不据此挑选发布点。",'','## 排除一次扰动碰巧好或坏：预定的轮换复核','',
 '同一新根的8个真实独立扰动里，取一个生成诊断回执、另外两个作亲自验收、剩余五个才评分；枚举168种不重叠分配并先在根内平均，不拿它们扩充独立样本，也不重新训练。只使用训练结束且在所问回执到来前就确定的行动函数。','','|策略|轮换后每根效用增量|后效提问减该法|来源正 / 负 / 同（差值）|','|---|---:|---:|---:|']
 for nm in rot[0]['roles']:
  v=total(rot,'roles',nm)
  if nm=='learned':lines.append(f"|{names[nm]}|{v['value']/n:+.6f}|—|—|")
  else:
   key='learned-'+nm;z=total(rot,'pairs',key);lines.append(f"|{names[nm]}|{v['value']/n:+.6f}|{z['sum']/n:+.6f}|{sides([x['pairs'][key]['sum'] for x in rot])}|")
 lines+=['',f"同一后效提问和实际回执，可比较只更新那一项与允许未试五项一并调整。两种方法在 {co['different_from_self']}/{co['virtual_first']} 个轮换首回执上提名不同。跨操作转移随后较好 / 较差 / 同为 {co['cross_better']} / {co['self_better']} / {co['cross_tie']}。相对于完全不读回执，转向一个非查询项的 {co['changed_to_unprobed']} 次中，比原提名好 / 差 / 同为 {co['unprobed_better']} / {co['unprobed_worse']} / {co['unprobed_ties']}。这些是条件化诊断次数，不是独立失败数。", '',
 '## 不预先圈定提问地点：另一批全新任务','',f"这里只问出题权限。A段历史、六个能留用的终案、读取、两次验收完全相同，允许问六项之一或失败首局的任何合法单步替换（每根平均 {room['legal']/on:.2f} 种）。新首局 {oroot['ordinary']:,}、可调查失败 {on:,}；不读取主盲测结果决定是否运行，也未追加拟合。", '',
 '|提问方式|问到六项外|留用有益 / 有害 / 净平|在线每根效用增量|回访目标达成率|轮换后的效用增量|','|---|---:|---:|---:|---:|---:|']
 for nm in op[0]['roles']:
  v=total(op,'roles',nm);lines.append(f"|{names[nm]}|{v['qoutside']}|{v['help']} / {v['harm']} / {v['flat']}|{v['gain']/on:+.6f}|{v['goal']/on:.2%}|{v['rot']/on:+.6f}|")
 lines+=['','|开放决策价值减相应对照|真实配对效用差|较好 / 较差 / 同|来源正 / 负 / 同|轮换差|轮换来源正 / 负 / 同|','|---|---:|---:|---:|---:|---:|']
 for key in op[0]['pairs']:
  v=total(op,'pairs',key);nm=key.split('-')[1];lines.append(f"|对 {names[nm]}|{v['sum']/on:+.6f}|{v['win']} / {v['loss']} / {v['tie']}|{sides([x['pairs'][key]['sum'] for x in op])}|{v['rot']/on:+.6f}|{sides([x['pairs'][key]['rot'] for x in op])}|")
 lines+=['',f"开放价值提问在 {room['outside']}/{on} 根选择了六个终案以外的真实动作，事后不能直接留下这个诊断操作；其中 {room['outside_changed_nom']} 次相对受限提问改变了终案提名，{room['outside_leaves_differ']} 次改变最后留用。两种出题权限在这些根的真实回访效用：开放更好 {room['outside_win']}、更差 {room['outside_loss']}、持平 {room['outside_tie']}。搜索额外候选也有计算成本，等交互不是等总算力。", '',
 '## 实际轨迹例子（依来源和时序取首例，并非发生率）','']
 selected={}
 for w in r:
  for k,v in w['examples'].items():selected.setdefault(k,v)
 for key,tag in [('advice_helped','回执改选有利'),('advice_hurt','回执改选不利')]:
  if key not in selected:continue
  z=selected[key];lines.append(f"- {tag}：来源 {z['i']}/{z['k']}、任务 {z['rt']}。原想验证 {z['prior_op']}；先实试 {z['query']}，得到 {z['observed']}（局部类别、效用差、目标差），随后决定验证 {z['nom_op']}，两次整案实际效用差 {z['trial1'][1]:+g} / {z['trial2'][1]:+g}；未来8次相对B为 {z['gain']:+.3f}，若遮蔽回执为 {z['masked']:+.3f}。\n")
 if not selected:lines.append('这批未出现按定义可列的正反案例。')
 for nm,rows,cnt in [('A：获得历史',ar,total(ar,'cost')),('B：实试教问题',r,total(r,'native','trial')),('盲测主实验',r,total(r,'native','blind')),('另批开放问题',op,total(op,'native'))]:lines.append(f"- {nm}共实际运行 {cnt['episodes']:,} 个仿真回合，{cnt['steps']:,} 步（共同参照、教师分支、盲回访包括在内；上游筛选另列 native 原记录）。")
 lines+=['','**范围**：不训练LLM，不是全新领域迁移或与纯RL重排。用旧失败训练的是预期、如何试验以及下一步真要试什么；不是证明了失败的唯一原因。留用规则与单步编辑语法仍由研究者规定，开放出题也只在这个语法里。所有结果包括净平、反例、没有净优势的对照。原协议及接线失败记录保留。']
 out.write_text(txt(lines),encoding='utf8')
if __name__=='__main__':main()

