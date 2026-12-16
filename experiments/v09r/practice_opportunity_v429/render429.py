from results429 import P,read,AR,LABEL,arm
def fmt(x):return '—' if x is None else f'{x:+.6f}'
def vec(x):return ' / '.join(fmt(a) for a in x)
def pct(x):return f'{x*100:.1f}%'
def write(n,ls):
 with (P/n).open('x',encoding='utf8') as f:f.write('\n'.join(ls)+'\n')
def cases(v):
 t=['# V429｜从事前猜想到事后取舍','', '同一场景里，实验台额外付费运行两种第八次实践，用于比较；模型当场只看自己拿到的那一份反馈。以下按每类第一例展示，不用案例推断比例。完整分母见主结果。']
 ends=['两项都没保住','只保住准时','只保住完好','准时且完好']
 for name,r in v.items():
  bc=r['base8'];d=r['route']['adaptive'];o=r['opportunity']['raw'][bc];p=r['process_forecast'];word=p['wording'];y=r['halves'];x6,x7=p['actual67'];ft=r['fork'][str(d)];z=ft['r8']['code'];z9=ft['r9']['code'];real=r['expect_end_given_base'][str(d)];label=lambda a:'留' if a else '不留'
  t+=['','## '+name,'',f"来源 {r['i']}、窗口 {r['w']}、轨道 {r['k']}、案 {r['u']}，根 {r['root']}。任务看{'准时' if r['g']==1 else '完好'}；目标整套改法 {r['target']}，备选 {r['contrast']}。",'',
  f"1. **先说过程预测。** 候选解释一：{word['H1']}；候选解释二：{word['H2']}；其余保留未知。要检验的是“{word['test']}”。第六次目标试验实际看到“{word['outcomes'][x6]}”；在第七次试之前，若第七次也打平，解释一/二给“{word['outcomes'][x7]}”的概率分别为 {pct(p['before7'][0][x7])}/{pct(p['before7'][1][x7])}。实际第七次打平且看到的正是这个读数。两次后的判别：{r['process_status']}。",
  f"2. **还没看两种改法的第八次结果。** 原法是“{ends[bc]}”时，模型对“再试目标 / 先试另一法”的校准后机会价值预测是 {vec(r['g_hat'])}。相对只等最后确认，历史推演给两条路的增留概率分别为 {pct(o[0][2])}/{pct(o[1][2])}，撤回概率为 {pct(o[0][3])}/{pct(o[1][3])}。选了{'先试另一法' if d else '直接试目标'}；V428在同样局势会选{'先试另一法' if r['route']['info428'] else '直接试目标'}。",
  f"3. **实际遇到的反馈。** 第八次所选试法的终态是“{ends[z%4]}”，相对原法的计分差 {z//16-2:+d}。对这个终态，假设目标改法在新实践中有益/有害，两说事前给出的概率分别为 {pct(real[0][z%4])}/{pct(real[1][z%4])}。另一个付费对照实际得到 {r['observed8'][1-d]//16-2:+d}，不公开给自选路径。第九次必须实试目标整套：原法“{ends[z9%16//4]}”，目标“{ends[z9%4]}”，差 {z9//16-2:+d}。",
  f"4. **判断与验证。** 只看第九次的策略会{label(r['confirmation_only']['keep'])}；新的完整路线{label(ft['full'])}，V428路线{label(arm(r,'info428')[1])}，固定重试路线{label(arm(r,'fixed_target')[1])}。新路线真实用 {arm(r,'adaptive')[2]} 步。决定锁定后才运行两批各16次目标对原法：净值总和为 {y[0][0]:+d}、{y[1][0]:+d}。两批异号或为零时，不为原因定性。"]
 write('CASE.md',t)
def main():
 v=read(P/'result.json');p=v['primary'];s=v['secondary'];m=v['meta'];n=p['n'];a=p['selection'];t=p['policies'];q=t['adaptive'];qt=t['fixed_target'];qo=t['ordinary'];qi=t['info428'];ac=t['confirm'];h=a['heads'];ds=v['practice']['development_only'];z=t['omit_target_value'];nn=v['primary_nontie'];diff=a['nonzero_between_branches']
 txt=['# V429｜两次打平后，下一次实践应该拿来查什么？','',
 f"在 {m['count']['ordinary']:,} 次普通调度任务中，先前两种判断有分歧且目标实试两次都打平的共有 **{n} 案、{p['distinct_roots']} 个不同根、{p['sources']} 个来源**。本轮只训练了选试法的两项价值估计，不改任务策略、留用判据或V428的反馈读取权重。不是追逐地图重训，也不是从零强化学习。盲测共8来源×48窗口；原判断一致的抽样双平案例 {s['n']} 个另报。",'',
 '**试之前先写预测。** 每个可能的原法终态下，分别估计“直接重试目标”和“先试另一法”相对“只等最后整套确认”会不会改变留用，以及改变是否经得起新实践。先封存两个预测，看到原法终态才选路；不看另一条路的结果。两条等预算路线最后都在新的扰动上亲试准备保留的目标。例子包含具体的过程猜想、是否有辨别力、当时的读数和随后两批实测。','',
 '## 现场等预算比较','',
 '净效用是“最终实际决定”相对沿用原法的平均改变量（每案另用32次成对测试）；不是成功率。一次额外练习的价值用能否帮模型做对决定衡量，不奖励改得多。表中步数只计选案后的 t8、t9，少一次/少两次的基线不标作等预算。','',
 '|试法及反馈使用方式|试另一法|保留改法|实付步数|平均净效用|新方法减该法|','|---|---:|---:|---:|---:|---:|']
 for k in AR:
  y=t[k];txt.append(f"|{LABEL[k]}|{'—' if y['contrast'] is None else y['contrast']}|{y['keep']}|{y['steps']:,}|{fmt(y['future_net'])}|{fmt(y['delta_self'])}|")
 txt+=['','## 反馈有没有真正改变判断？','',
 f"- 若用原来的信息选择器，选路与新法不同 {qi['route_different']}/{n} 次，最后留不留真的不同 {qi['decision_different']} 次；其中新法按后32次改好/改坏/平 {qi['better']}/{qi['worse']}/{qi['changed_tied']}。这两个阶段不能混为一谈。",
 f"- 新法随原法终态而改变试法的预测表有 {a['choice_depends_on_base']}/{n}；遇到实际终态后选另一法 {q['contrast']} 次。相对只在最后确认目标，额外一次实践使它增留/撤回 {a['final_vs_confirmation_split']['upgrade']}/{a['final_vs_confirmation_split']['withdraw']} 次，均值 {fmt(ac['delta_self'])}；两批各16次的差是 {vec(ac['difference_eval_halves'])}。相对同一条路径只看计分、遮掉行动额外证据，最后决定差 {t['own_mask']['decision_different']}，改好/改坏/平 {t['own_mask']['better']}/{t['own_mask']['worse']}/{t['own_mask']['changed_tied']}。",
 f"- 让实际运行的两种试法分别做最后决定，有 {a['fixed_branches_choose_different']} 案的决定不同，而只有 **{diff}/{n}** 案两种试法对应的后32次平均净效用不一样。在这 {diff} 案中新选择器选中较好 {a['correct_when_consequential']}、较差 {a['wrong_when_consequential']}。其余 {a['unchanged_or_held_tied']} 案是决定相同或在这32次评估中相抵，不能说两条路总体等效。",
 f"- 若只问“试另一法可能得多少”，不扣“放弃直接练习会错过什么”，选路变 {z['route_different']} 次，最终决定变 {z['decision_different']} 次；新法相对消融改好/改坏/平 {z['better']}/{z['worse']}/{z['changed_tied']}，净差 {fmt(z['delta_self'])}。该对照未遮真实行动反馈。",
 f"- 额外两次实践之后，对目标后果有足够行动特异证据以明确支持有益或有害倾向的为 {a['named_target_explanation']}/{n}；其余不作明确归因。先前两次打平时的过程状态计数：{a['upstream_process_status']}。可作行动决定不等于找到了确定原因。",
 '', '## 模型是否估准了实践机会','',
 '|额外一次实践|事前平均预测（未校准→已校准）|实际相对只确认的平均值|事前估计均方误差（原始/校准/恒猜零）|令留用改变|两批均支持 / 均反对 / 其他改变|','|---|---:|---:|---:|---:|---:|']
 for i,lbl in enumerate(('直接重试目标','先试另一法')):
  z0=h[i];txt.append(f"|{lbl}|{fmt(z0['mean_raw'])} → {fmt(z0['mean_corrected'])}|{fmt(z0['mean_observed'])}|{z0['mse_raw']:.6g} / {z0['mse_corrected']:.6g} / {z0['mse_predict_zero']:.6g}|{z0['changed']}|{z0['both_support']} / {z0['both_oppose']} / {z0['other_changed']}|")
 for i,lbl in enumerate(('直接重试','先试另一法')):
  ar=a['choice_groups'][str(i)];txt.append(f"- 在新法选择{lbl}的 {ar['n']} 案，事前估的两条路（目标/另一法）{vec([ar['estimated_T'],ar['estimated_C']])}；事后两条付费对照实测 {vec([ar['realized_T'],ar['realized_C']])}。")
 mm=a['target_counterfactual_nonzero_when_alt'];dd=a['both_predictions_nonpositive'];raw=v['practice']['fit']
 txt+=['',f"在 {q['contrast']} 次换问中，实际直接重试本会得到非零目标计分 {len(mm)} 次。其中有 {sum(r['keepC']!=r['keepT'] for r in mm)} 次确实使两条路决定不同。不能把每次选另一法都当作错过收益。另有 {dd['n']} 案两项预测都不大于零；仍照设计实试两次。该子集已选路线相对只确认的实测值 {fmt(dd['actual_picked'])}，不是在现场试过一个可主动少练的策略。",
 '', '## 能说明多大范围','',
 f"主组新法相对固定目标，两批评估净差 {vec(qt['difference_eval_halves'])}；按出现窗口的前后各24窗，净差 {vec(qt['difference_window_halves'])}；逐一去掉一个来源范围 {vec(qt['leave_one_source_out'])}。相对普通补练则分别为 {vec(qo['difference_eval_halves'])}、{vec(qo['difference_window_halves'])}、{vec(qo['leave_one_source_out'])}。逐一去来源不是置信区间。",
 f"在次要的原一致双平组，n={s['n']}，新减固定目标 / 原信息法 / 普通分别为 {vec([s['policies'][k]['delta_self'] for k in ('fixed_target','info428','ordinary')])}。另外 {nn['n']} 个原争议非双平案没有启动新选择器（旧过程减普通 {fmt(nn['old_minus_ordinary'])}）；包括这些案例的全部 {v['all_disputed']['n']} 个原争议案，新减普通 {fmt(v['all_disputed']['new_minus_ordinary'])}。",
f"历史校准：{raw['roots']} 个根训练选择器（其中原争议双平 {raw['primary_roots']} 个），另 {ds['roots']} 个根为开发留出（原争议双平 {ds['primary_roots']} 个）；这些留出曾用于上游读法，不能称全系统盲测。库B/R/C分别 {m['historical_root_counts']} 个根且互不重叠。每个相似历史的8×7种不同扰动配对只是推演，不当作56次独立新实践。有限菜单、既有假说和冻结留用器都保留；本轮检验怎样选一次实践，不证明模型能从零发明原因或形成了通用强化反馈学习。",
 f"本次实际采集含公共前缀、两种付费对照和锁后验证，共 {m['physical']['episodes']:,} 个物理回合、{m['physical']['steps']:,} 步，墙钟 {m['native_wall_seconds']/60:.1f} 分钟；全部双平案的选法推演合计 {m['selection_cpu_seconds']:.1f} 进程CPU秒（非整机训练成本）。每个等预算策略只付自己走的路线，对照的结果不进模型。8个来源的原生轨迹、预测先后顺序和总步数已逐项核对。",'',
 '[过程案例](CASE.md) · [逐案表](primary_cases.tsv) · [公式](MODEL.md) · [事前方案](PROTOCOL.md) · [完整结果](result.json) · [轨迹复核](blind1/audit.json)']
 if (P/'trace_gap.json').is_file():
  g=read(P/'trace_gap.json')['cells']['same_terminal_and_score']
  txt[1:1]=['',f"**结论：**这批有争议的双平案例中，新选法比上一版少走弯路，但没有胜过普通补练。更值得追查的是过程信息：第八次两种试法在 {g['cases']} 案中终态和净分完全相同，其中 {g['different_even_within_common_length']} 案在共同可见步上却有不同的观测向量。当前第八、九次的读法只取终态和净分，这些中间变化没有直接进入这两次的更新。区别是真实记录，不是已知原因；下一轮应事先预报一个有辨别力的变化，实试后检验它是否真的该改变判断。[逐步实录定位与分母](SIGNAL.md)"]
 write('RESULT.md',txt);cases(read(P/'examples.json'))
if __name__=='__main__':main()
