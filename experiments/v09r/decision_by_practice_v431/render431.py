from results431 import *
def val(x):return '—' if x is None else f'{x:+.6f}'
def pair(x):return ' / '.join(val(t) for t in x)
def main():
 p=rd(P/'result.json');u=p['primary'];s=p['secondary'];t=u['conflicts']['all'];rt=u['conflicts']['request'];nt=u['conflicts']['decline'];ax=u['algorithms'];dd=u['compare'];sup=p['archive']['oof'];tr=u['stored_only_unused_retest_process']['requested_net_zero'];hist=rd(P/'fit'/'archive_alternatives.json');assert hist['complete']
 def desc(s):
  a=s['better_worse_equal'];return f"{s['difference']}（{a['better']}/{a['worse']}/{a['equal']}）"
 cl=['# V431｜换了看法，值不值得换做法？','',f"本轮用 {u['n']} 个预先定义的主组案例（{u['roots']} 个不同根）检验一件事：同一路线、同一终态，看见一个事先选好的过程现象后，模型能不能从自己过去的实试后果判断，是照建议改、保留原法，还是再试一次？“留用”指采纳整套行为改变，不是认定某个猜想为真。",'',
 '## 模型亲自做了什么','',f"上一轮的两个行动建议在 {t['n']} 案意见相反，其中建议新增留用 {t['suggest_adopt']}，建议撤回 {t['suggest_drop']}。本轮保留过程证据对概率的更新，不要求每次更新都改变动作；学出的当场头同意了 {t['accept_now']} 条建议，最后同意 {t['accept_final']} 条。其余主组案例的两个建议本来就一致。两次后来验证中，所选中途读数相对遮住它的对数损失改善为 {pair(u['belief']['choice']['log_gain_batches'])} nats；这是对未来净效果符号的预测，不是原因正确率。",'',
 f"模型在看下一次结果前先写下五档净分（−2 到 +2）的五个决定，再决定是否复试。{t['n']} 个分歧中请求了 {t['requests']} 次；申请后的实际净分五档计数 {t['requested_score_histogram']}。复试相对其当场判断改了 {t['actually_changed_after_test']} 次：按锁定后32次的实测净值，改好/改坏/打平为 {t['changes_after_test']['better']}/{t['changes_after_test']['worse']}/{t['changes_after_test']['equal']}。把申请案实际复试结果换成固定输入「持平」、仍查同一张事前表，最终决定会有 {t['actual_differs_from_substituting_zero']} 个不同；这是锁后诊断，不能当作新的事前对照，也不表示持平一律没有信息。",'',
 '## 同样练习机会下的行动后果','', '每案的净效用 = 最终是否采用目标 × 目标相对原法在两批各16次新扰动上的平均净差。采用原法时增量为0。高为好，不是游戏分或胜率。动作由t9或付费t10锁定，结果用t24…55另测。步数计比较决策额外使用的完整试法，公共前缀和锁后验证不在这列；实收总账另列。','',
 '|方法|留用|复试|诊断与确认合计步数|每案平均净效用|两批各自净效用|','|---|---:|---:|---:|---:|---:|']
 for k in NAMES:
  a=ax[k];cl.append(f"|{NAMES[k]}|{a['kept']}|{a['retests']}|{a['practice_steps']:,}|{val(a['utility'])}|{pair(a['two_batches'])}|")
 cl[2:2]=['**本次结果：** 在这批双平争议案上，选择性复试与每逢分歧必试作出了完全相同的最终决定，却只试了12次而非32次，少用809个环境步。不过，相对不再复试，它只改好1案，另2案改了决定但测得持平；相对“遮住中途读数”的同路基线，平均净效用仍较低。11次净分持平的自选复试中，11次都真的改变了动作和可见过程，模型却只收到一个零。下一步值得检验的是：在同一次实试中，让模型提前押明不同猜想各会看到什么，再看过程反馈是否比只看终分更能纠正决定，而不是再加一道留用门槛。','']
 cl+=['','两组普通补练都正常学习，前两次直接练目标。给予相同复试清单，是为拆开“选谁多练”与“怎样读反馈”，不表示普通法独自学会申请。必试对照实际支付所有分歧；不申请的策略未看这次结果。','',
 '|配对差（前者减后者）|每案净差|两次验证净差|变了几个决定（好/坏/平）|逐一去掉一个来源的均差范围|','|---|---:|---:|---:|---:|']
 for k in ['now-masked','now-trusted','now-direction','optional-now','optional-masked','optional-trusted','optional-direction','optional-simple_yoked','optional-ordinary_yoked','optional-always']:
  a,b=k.split('-');v=dd[k];cl.append(f"|{NAMES[a]} − {NAMES[b]}|{val(v['mean'])}|{pair(v['two_batches'])}|{desc(v)}|{pair(v['loo'])}|")
 cl+=['','逐一去来源和两批分解是稳定性描述，不是置信区间。固定来源和同根扰动不能都算成独立实验。', '',
 '## 怎样知道障碍在哪一步','',
 f"1. **学会同意/拒绝，还是只学了总方向？** 不看情境的历史基准学出的规则在本训练库恰好是：倾向同意撤回、不同意新增留用。与它相比，当场模型改变 {dd['now-direction']['difference']} 个决定，均差 {val(dd['now-direction']['mean'])}。分开看：新增建议 {u['conflicts']['add']['n']} 条，最终接受 {u['conflicts']['add']['accept_final']} 条；撤回建议 {u['conflicts']['withdraw']['n']} 条，最终接受 {u['conflicts']['withdraw']['accept_final']} 条。这个控制使得“少改一些”不能冒充学会经验适用性。",
 f"2. **申请能挑到值钱的实践吗？** 必试对照让未申请者的实际复试也可在锁后单独计账：申请案若都按事前表使用复试而非当场决定，平均净差 {val(rt['mean_real_gain_of_always_testing'])}；未申请案为 {val(nt['mean_real_gain_of_always_testing'])}。这是请求人群内各自的实测差，不是两个不同人群处理效果的随机对比。只有实际后果区分开这些选择，才能说本次试验教会了系统如何更好地反应。",
 f"3. **持平是真的没发生事，还是反馈只交了一个数？** 本轮模型在t10只读整套净分，不看中途轨迹。在 {tr['n']} 个复试持平的申请案中，编辑真的改变行动 {tr['rule_actually_changed_action']} 次，与原法同时间步上公开观测有差异 {tr['any_aligned_public_change']} 次，终态类别不同 {tr['endpoint_changed']} 次。沿用t8已选的时点和通道，低/同/高/缺读为 {tr['earlier_question_low_same_high_missing']}。这是用原始轨迹做的锁后定位，不是新模型已利用这些信息，也不是把t8的预测硬套到t10。",
 f"4. **多少历史真正教了“值得再试”？** 训练分歧来自 {sup['all']['roots']} 个根、{sup['all']['rows']} 条轮转记录；折外当场/复试判断不同 {sup['all']['vote_differences']} 条，但“判断不同且后续净后果非零”仅 {sup['all']['usable_gain_rows']} 条/{sup['all']['usable_gain_roots']} 根。主争议层仅 {sup['disputes']['usable_gain_rows']} 条/{sup['disputes']['usable_gain_roots']} 根。更多同根轮转不等于更多独立经验。训练集和另一个旧实践库C上，可选复试法对遮读数的分歧内加权差分别为 {val(p['archive']['D']['optional_weighted_vs_mask'])}、{val(p['archive']['C']['optional_weighted_vs_mask'])}；C仅对新行动头留出、不是全系统盲测。训练实现为整个D库的两层各半、层内根等权，未对8个来源再等权。",'']
 diag=u['stored_only_unused_retest_process'];gd=diag['signed_forecasts_vs_locked_outcomes']['conflicts']
 if gd['n']:
  cl+=['**翻转收益有没有估准？** 把两批合计32次的平均后果作为这里的有限测量，分歧案真实平均翻转优势 '+val(gd['measured_G'])+'；当场模型预测应采纳与应拒绝的案例分别实测为 '+val(gd['measured_G_when_model_favours_flip'])+'、'+val(gd['measured_G_if_model_declines_flip'])+'。当场、付费再试、只看历史总方向、恒报零四种预测的均方误差分别为 '+' / '.join(f"{gd['heads'][k]['mse_to_pooled']:.6f}" for k in ['now','after','direction','predict_zero'])+'（越低越好）。','']
 cl+=['**复试的应对表能不能被现实触发？** 有 '+str(diag['requests_relying_only_on_extreme_scores'])+' 次申请在 −1、0、+1 时决定完全相同，只对极端结果敏感。再用已付的原法和参考终态计算本次四种可能终态对应的代数净分集合，有 '+str(diag['requests_no_decision_variation_on_actual_original_ref_net_support'])+' 次申请在这个集合内无论如何都不会区分行动。这个集合是在测试以后用于诊断，不向模型泄漏，也不保证集合中的每种终态都物理可达。t8模型有分猜想的事前过程概率；t10只有净分到决定的应对表，并没有声称主动找出了新区分性过程读数。','']
 ac=hist['groups']['C']['1'];dc=hist['groups']['D']['1']
 cl+=['**历史中是否曾有可区别的实际情形？** 从早先已经付费的目标和另一种试法中，只看同一扰动、同个试前所选通道。在旧外部库C的原判断争议层，'+f"{ac['records']} 条轮转来自 {ac['roots']} 根；两种试法都得零净分的有 {ac['both_net_zero']} 条，两边都可见同个通道 {ac['both_net_zero_visible_same_question_on_both']} 条，其中过程方向却不同 {ac['both_net_zero_but_same_question_two_distinct_observations']} 条/{ac['both_net_zero_question_diff_roots']} 根。D库相应有 {dc['both_net_zero_but_same_question_two_distinct_observations']} 条/{dc['both_net_zero_question_diff_roots']} 根。遇到同根重复但凭t9前资料无法唯一对应的历史记录仅在此项排除（D争议层 {dc['ambiguous_up_to_t9_excluded']} 条、C争议层 {ac['ambiguous_up_to_t9_excluded']} 条）。这说明“再练一次只交分数”可能压缩了真实变化，不证明这些变化都能区分好改法，更不证明某通道是失败原因。",'',
 '## 证据范围与复现','',
 f"次要原判断一致的抽样双平组 {s['n']} 案，可选复试相对当场、V429、同机会普通法的均差分别是 {val(s['compare']['optional-now']['mean'])}、{val(s['compare']['optional-masked']['mean'])}、{val(s['compare']['optional-ordinary_yoked']['mean'])}。所有原争议案 {p['all_disputes']['n']} 个（含 {p['all_disputes']['non_double']} 个不启动本方法的非双平），可选复试法相对同机会普通法 {val(p['all_disputes']['all_optional_minus_ordinary_yoked'])}。两层分别报告，不混成大样本。",
 f"全现场按预定8来源×64窗×两轨运行。调度 {p['counts']['ordinary']:,} 个普通任务，物理账 {p['physical']['steps']:,} 步；墙钟 {p['native_wall']/60:.1f} 分钟。训练为历史实试后果上的三个轻量岭模型（不是人给‘该怎么改’的标签）；新盲测期间参数未变。模型能够改变信念和动作，不能自动发明任意机制或确定因果，也没有证明适用于其他地图。",'',
 '[完整数值](result.json) · [现场主组逐案](primary_cases.tsv) · [按过程读实例](CASE.md) · [实试时间线与成本核对](blind1/audit.json) · [数学模型](MODEL.md) · [事前方案](PROTOCOL.md) · [历史有效样本](fit/support.json) · [已付两种试法的过程差异](fit/archive_alternatives.json)']
 writet('RESULT.md','\n'.join(cl)+'\n')
 print('RESULT.md written')
if __name__=='__main__':main()
