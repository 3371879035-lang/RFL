from results430 import P,read,arm,NAMES
def fmt(x):return '—' if x is None else f'{x:+.6f}'
def vec(x):return ' / '.join(fmt(v) for v in x)
def pct(x):return f'{100*x:.1f}%'
def emit(n,rows):
 with (P/n).open('x',encoding='utf8') as f:f.write('\n'.join(rows)+'\n')
M=['低于','等于','高于','没有共同读数'];K=['目标今后有益','有害','本批未分']
def cases(rs):
 rows=['# V430｜从事前两种解释到事后留用','', '每类按来源、窗口、案例的顺序取首例（存在才展示）。每次都是同一条选定路径的有读数/遮住读数，且两组终点和最终整套目标复试完全相同。']
 for name,r in rs.items():
  d=str(r['route']['adaptive']);d0=int(d);f=r['details430'][d]['choice'];b=r['fork'][d];a=r['process430'][d]['choice'];out=f['seen'];m=out['event'];j=f['j'];g=r['g'];pp=f['base_forecast'];cond=f['realized_z8_forecast'];x=r['halves'];tr=r['process_forecast'];lbl=lambda k:'留用目标改法' if k else '保留原做法'
  pred='；'.join(f"{lab}时：{' / '.join(pct(t) for t in v)}" for lab,v in zip(K,pp))
  rows+=['','## '+name,'',f"来源{r['i']}、窗{r['w']}、轨道{r['k']}、案{r['u']}。目标是{'准时' if g==1 else '完好'}；第一次额外试{'另一做法' if d0 else '目标改法'}，最后一律实试目标整套。",'',
  f"1. 早先两次目标试验都是平手。旧过程问题是“{tr['wording']['test']}”；此前结论：{r['process_status']}。新的问题不是“谁真的造成失败”，而是某个中途现象是否能让不同后果假说分开。",
  f"2. **改法运行前**，选定查首次实际改变动作后第{j//8+1}步的公开通道{j%8+1}。相对同扰动原法的四种预报按“低、相同、高、缺读”依次是：{pred}。这张表在本次处理的改法启动前就已封存。",
  f"3. **真实反馈**：约定步 t={out['t']}，原法/所试改法的读数为 {out['base']}/{out['acted']}，即“{M[m]}”。该试法相对原法的终态净分 {r['observed8'][d0]//16-2:+d}；新扰动上再执行目标改法，净分 {r['observed9']//16-2:+d}。只用事先选中的这个读数；读不到就不从缺失推断好坏。",
  f"4. 两次终态和净分都已知时，遮住中途读数给出的后果分布（益/损/未分）为 {' / '.join(pct(v) for v in b['r9']['full'])}；加入这条读数后为 {' / '.join(pct(v) for v in a['p'])}。两者的留用判断值 {fmt(b['value'])} → {fmt(a['value'])}，决定 {lbl(b['full'])} → {lbl(a['keep'])}。",
  f"5. **决定之后**，另外两批各16次目标对原法的净效果总和为 {x[0][0]:+d}、{x[1][0]:+d}。两条对照都花了 {arm(r,'selected')[2]} 个实际环境步。有限次的正负只能检验这个决定，不能给原因盖章。"]
 emit('CASE.md',rows)
def main():
 v=read(P/'result.json');p=v['primary'];s=v['secondary'];x=p['algorithms'];se=s['algorithms'];ev=p['evidence']['choice'];re=p['evidence']['random'];au=v['audit'];tr=v['training'];fit=v['fit'];n=p['n'];dl=fit['tables']['development'];cal=fit['tables']['fit'];y=x['masked'];o=x['ordinary'];r=x['random'];sg=p['subgroups'];cls=x['selected'];top=next(iter(ev['fields']));j=int(top);same=sg['same_terminals_and_score'];var=sg['same_terminals_but_different_aligned_observation'];z9=ev['stage']['t9'];z8=ev['stage']['t8'];rd9=re['stage']['t9']
 rows=['# V430｜两次打平后，让模型在试前自己挑一个过程读数','',f"在 {au['counts']['ordinary']:,} 个普通调度任务中，按原规则找出 {n} 个有争议的双平案例（{p['roots']} 个不同根），另有 {s['n']} 个原判断一致、抽样进入的双平案例单独分析。V429的选路和旧终态读法完全冻结；这一轮只添一个可遮住的中途读数。最终留用判断仍须亲试目标整套。",'',
 '## 1. 模型事前说了什么？实际读到了什么？','',
 f"训练网络从 {tr['root_count']:,} 个历史根的真实实践中学习。可供挑选的是8个公开通道×3个相对时点，不给模型任何一个通道的因果标签。对每个可能读数，网络先按“目标今后有益 / 有害 / 这批未分”三种假说预测低、相同、高和缺读的概率；模型按已知终态后仍有望区分假说的信息选择。先封存预测，才能运行改法。在真实测试的 {n} 案中，模型实际用了 {ev['number_of_fields']}/24 种读数。最多的是动作改变后第{j//8+1}步、通道{j%8+1}（{ev['fields'][top]} 次）。有共同读数 {ev['n_readable']} 次，缺读 {n-ev['n_readable']} 次；真实低/相同/高/缺读为 {ev['event_counts']}。缺读时 {ev['missing_did_not_change']} 次完全沿用遮读数基线。",
 f"在有读数的条件下，益、损两种假说事前给出的最可能方向不同有 {ev['rivals_top_direction_diff']}/{n}；三方向分布的平均总变差 {ev['mean_rival_TV_visible']:.4f}。事前预测不同不等于事后真能分清。额外实践中的试法是重试目标 {n-cls['alt']} 次，先试另一法 {cls['alt']} 次。{p['selected_vs_random_same_field']} 案随机对照恰好选了相同读数，仍计入等成本比较。",'',
 '## 2. 新反馈是否让后果判断更准？','',
 '后果标签来自决定锁定后两批各16次新实践，相对原法净值的符号，为正、负、零各一类。表中是加入读数后相对**同路、同终态但不读中途量**节省的对数损失（nats/案；正为预测改善），与分数、成功率和某种解释为真的概率都不同。','',
 '|读数|看完第八次，两批验证|又在新扰动确认目标后，两批验证|最后的 Brier 改善，两批|','|---|---:|---:|---:|',
 f"|模型事前选择|{vec(z8['gain'])}|{vec(z9['gain'])}|{vec(z9['brier_gain'])}|",f"|公开随机，仍用同一个网络解读|{vec(re['stage']['t8']['gain'])}|{vec(rd9['gain'])}|{vec(rd9['brier_gain'])}|",f"|完全遮过程量|0 / 0|0 / 0|0 / 0|",'',
 f"两批标签计数（益/损/未分）为 {p['K_by_half'][0]} 与 {p['K_by_half'][1]}，标签一致 {p['two_K_labels_agree']}/{n}。选择减随机的最终对数得益为 {vec(p['selected_minus_random_final_K_log_gain'])}；选择对遮读数的按根等权得益 {fmt(ev['t9_gain_equal_roots'])}，逐一去掉一个来源范围 {vec(ev['t9_gain_loo'])}（不当作置信区间）。最终平均后验总变差 {z9['mean_TV_read_vs_mask']:.4f}，最可能类别改变 {z9['posterior_argmax_changed']} 次，益对损的赔率变化达两倍有 {ev['final_tilt_odds_at_least_double']} 次；均不是原因真值。",'',
 '## 3. 真实决策与代价','',
 '每个等预算策略一次诊断、一次目标整套确认。平均净效用是所作决定相对沿用原法在锁后32次上的平均变化；不是游戏成功率。','',
 '|方法|先试另一法|留用改法|实际步数|平均净效用|V430 减该法|','|---|---:|---:|---:|---:|---:|']
 for k,name in NAMES.items():
  a=x[k];rows.append(f"|{name}|{'—' if a['alt'] is None else a['alt']}|{a['keep']}|{a['cost']:,}|{fmt(a['utility'])}|{fmt(a['selected_minus'])}|")
 rows+=['',f"- **同路径因果对照限于这项实现**：加过程读数使最终决定改变 {y['different']} 次（增留 {y['upgrade']}、撤回 {y['withdraw']}）；按后32次净值，改好/改坏/平 {y['better']}/{y['worse']}/{y['changed_equal']}。其中两批都支持改变 {y['different_supported_both']}，两批都反对 {y['different_opposed_both']}。两半净效用差 {vec(y['delta_by_eval_half'])}；前/后24窗 {vec(y['delta_by_window_half'])}，去一来源 {vec(y['loo'])}。",
 f"- 对普通补练，新法净效用差 {fmt(o['selected_minus'])}，两批 {vec(o['delta_by_eval_half'])}，去一来源 {vec(o['loo'])}。对同路随机读数，最终决定不同 {r['different']} 次，改好/改坏/平 {r['better']}/{r['worse']}/{r['changed_equal']}。这些比较分别问整套方法与读数选择本身，不能互相替代。",
 '', '## 4. 对准上一次发现的断点','',
 f"本轮两种付费试法有 {same['n']} 案终态和净分相同，其中 {var['n']} 案在共同可见步上记录的公开观测不同。在这 {var['n']} 案里，若把模型事先对自己那条路径选的问题也问另一条已付路线，且两边都读得到，确实观察到不同方向的有 {var['chosen_question_shows_different_direction_on_other_paid_route']} 案。这是锁后定位，不能拿另一路信息教本案模型。这个子组内，直接加入中途反馈改变决定 {var['selected_vs_mask_changed']} 次，对数损失改善 {fmt(var['selected_vs_mask_K_log_gain'])}，平均决策净差 {fmt(var['selected_vs_mask_net'])}。轨迹不同、读数不同、后果可辨及值得修改，是四个不同问题。",
 f"次要原判断一致组（{s['n']}案），新法减同路遮读数的后果对数得益 {vec(s['evidence']['choice']['stage']['t9']['gain'])}，最终决策净差 {fmt(se['masked']['selected_minus'])}，减普通补练 {fmt(se['ordinary']['selected_minus'])}。{v['all_disputes']['nontie']} 个原争议非双平案没有启动本方法；全部 {v['all_disputes']['n']} 个原争议案合计，新法减普通 {fmt(v['all_disputes']['selected_minus_ordinary_all'])}。",
 '', '## 实现、边界与可复查材料','',
 f"小网络 {tr['parameters']:,} 参数、CPU 训练 {tr['epochs']} 轮；每轮 {tr['rows_per_epoch']:,} 条训练组合，复用历史扰动，不冒充独立样本。C训练半 {cal['roots']} 个不同根学习读取强度 λ={fit['scale']:.4f}，开发留出 {dl['roots']} 根。两半中的原争议双平只有 {cal['primary_roots']} 和 {dl['primary_roots']} 根；C也曾用于上游模型，不是系统盲测。独立检验用全新的8来源×48窗。实际现场采集 {au['physical']['episodes']:,} 个回合、{au['physical']['steps']:,} 个物理环境步，墙钟 {v['native_wall']/60:.1f} 分钟，含公共前缀、独立对照和验证。所有双平案新增事前/确认前过程预测累计 {au['head_cpu_seconds']:.2f} 进程CPU秒；另计原V429选法 {au['selection_cpu_seconds']:.2f} 秒。按原生轨迹逐案重建试前封存、已付动作、前缀读数、最终决定与后续验证，并核对总步数，没有采用另一条实试结果或评估标签。",
 '该法只会在有限菜单中选择可检验的预测，不会自动发明原因。发出新判断需要后续实践支持；单一过程相关性不是因果证据，盲测也没有在线更新网络或在局内中途改动作。','',
 '[逐案实例](CASE.md) · [全部主组逐案表](primary_cases.tsv) · [事前方案](PROTOCOL.md) · [数学模型](MODEL.md) · [完整数值](result.json) · [原生轨迹复核](blind1/audit.json)']
 dg=p['evidence']['consequence_vs_decision'];rows+=['','### 进一步区分“辨别方向”与“估准改法价值”','',f"按两批实际标签分组，所选读数对有益/有害/本批持平三类的最终平均对数得益依次为 {vec(dg['choice']['log_gain_by_later_K'])}，三类等权 {fmt(dg['choice']['equal_class_log_gain'])}；随机读数相应为 {vec(dg['random']['log_gain_by_later_K'])}。模型留用值对两批真实目标净效用的均方误差改善为 {vec(dg['choice']['value_MSE_reduction'])}（正才是更准）。这区分“猜对益或损的方向”和“猜对值得改多少”，不能用前者替代后者。",'','条件模型显式输入了公开任务表示、试法和终态，但没有逐项输入先前t6、t7的原始过程读数；若那些未输入的读数与新见证相关，可能有残留重复证据。测试时更新的不是一个已经发现真因的概率。']
 if (P/'decision_gap.json').exists():rows[1:1]=['','**结论：**在主组，同路径读到事前选的中途现象后，两批验证的后果概率都稍准了，最终决策却都变差了。238/255 案的最后两次现场净分都是零，34 次决定翻转全部在这部分；24 次从不留改为留用，贡献了 33 个累计损失单位中的 29 个。读数值得保留为待检验的线索；现有“概率移动就按历史平均效果加到留用值上”的规则不宜升级为默认策略。[决策翻转和复核说明](DECISION.md)']
 emit('RESULT.md',rows);cases(read(P/'examples.json'))
if __name__=='__main__':main()
