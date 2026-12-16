from results432 import *
import sys
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else P
def fmt(x):return '—' if x is None else f'{x:+.6f}'
def fs(xs):return ' / '.join(fmt(v) for v in xs)
def pct(x):return f'{100*x:.1f}%'
def span(x):return fs(x) if x else '—'
def label(x):return 'AB'[x]
def desc(n):return ['低','持平','高','缺读'][n]
def main():
 o=rd(P/'result.json');g=o['groups'];u=g['main'];s=g['secondary'];ch=u['belief']['choice'];m=u['choice_minus']['masked'];cc=u['arms']['choice'];base=u['arms']['masked'];fh=rd(P/'fit'/'model.json');hist=rd(P/'data'/'prototypes.json');support=rd(P/'correction_check.json');prot=np.asarray(hist['centres']);check=ch['off_asked_channel_sensitivity'];cx=u['hypothetical_cross_half_type'];zeros=g['main_zero'];log=ch['log_gain_by_half'];source=ch['leave_one_source_log'];net=m['net_units_across_32']
 if min(log)>0:judgement='两个独立后验检验批次都支持：这一个事先选定的过程读数让模型更能预见同一改法在未来会反复出现哪种过程。'
 elif max(log)<0:judgement='两个独立检验批次里，加入过程读数都使模型对未来型态的判断变差。'
 else:judgement='两批后续验证对这一个过程读数的预测贡献并不一致。'
 rep=['# V432｜同一场复试，只改模型能听到的反馈','',
 f"主组 {u['n']} 案、{u['roots']} 个不同根，都是原先有争议且连续两次打平。{judgement}和只听终分相比，听过程使最终决定改变 {m['different']} 次，后32次实际净后果更好/更差/相同为 {m['better']}/{m['worse']}/{m['unchanged_outcome_despite_changed_action']}，每案平均净差 {fmt(m['mean'])}。能辨认重复出现的过程，不等于找到了导致失败的原因。",'',
 '## 试前到底预测了什么','',
 f"没规定哪个传感量是原因。先在另一个历史库的 {hist['n']} 个任务根（两个候选目标，{hist['targets']} 个配对对象）里，只用八次真实实践学出两种常见过程型态A/B，不输入好坏标签。举例说，动作首次不同后第1步，通道6高于原法，在两个历史原型里分别占 {pct(prot[0,29])} / {pct(prot[1,29])}；同一步通道1低于原法分别占 {pct(prot[0,0])} / {pct(prot[1,0])}。这两个型态是现实可检验的轨迹描述，两者都可能有益或有害。",
 '对新案例，两种猜想各自对同一问题给出低、同、高、缺读的概率。复试净分尚未知，所以同时预报各可能净分下的读数，在复试开始之前已锁定每个结果将怎样更新概率、是否留用。模型从24个时间点/通道组合中只选一个。原法、修改后的目标、扰动和此前学习完全相同；每种方法只能使用自己获准的一条读数。缺读不改变方向判断。','',
 f"主组模型真正选了 {sum(v>0 for v in ch['field_counts'])}/24 种问题，实测低/相同/高/缺读 = {ch['events']}。事前两种猜想所预测的最可能方向不同，有 {ch['prior_directional_modes_differ']}/{u['n']} 案。可读 {ch['readable']} 案；读完后发生概率最高型态翻转 {ch['modal_H_flips']} 次，未必是改对。后续两个独立的16次实践批有 {pct(u['repeat_agreement'])} 给出相同型态（仅按各自分布猜的一致率 {pct(u['chance_agreement'])}）。",'',
 '## 一条读数能不能辨别接下来会发生什么','',
 '这里的对数损失只衡量实际后续型态A/B：正数表示比同模型、同终分、遮读数的预测更准；不是效用，更不是原因概率。对所有原型采用同一批独立后果作检验。','',
 '|方法|相对遮住读数的对数得益（两批）|Brier改善（两批）|概率最高型态正确数（两批）|','|---|---:|---:|---:|',
 f"|同次试验只看净分|0 / 0|0 / 0|{ch['base_modal_correct_by_half']}|"]
 for key in ['choice','random','reuse']:
  v=u['belief'][key];rep.append(f"|{NAMES[key]}|{fs(v['log_gain_by_half'])}|{fs(v['brier_improvement_by_half'])}|{v['modal_count_improved_by_half']}|")
 rep+=['',f"模型选问题减随机问题的对数得益为 {fs(u['choice_minus_random_log'])}；减沿用上次问题为 {fs(u['choice_minus_reuse_log'])}。相对只看终分，逐一去掉一个来源的得益范围 {span(source)}，是敏感性检查，不是置信区间。模型对实际读数的试前预报（还没看到终分）按后来所属的型态检验，相对不区分型态的混合预报，对数得益 {fs(ch['pretest_log_likelihood_gain_by_later_type'])}。",
 f"若按训练口径每批只用前5次实践确定后续型态，得益 {fs(ch['log_gain_matched_five'])}；事后诊断把所问的整个通道（三个时点、两个方向）都从未来型态定义里剔除，其他通道给出的型态与原型态一致的比例分别为 {pct(check['label_same_as_full_by_half'][0])} / {pct(check['label_same_as_full_by_half'][1])}，读数对这个新指标的对数得益 {fs(check['log_gain_by_half'])}。这不是新训练、也不是独立新实验。",'',
 '## 能不能凭反馈作出更好的决定','',
 '每案净效用为被留用方案相对维持原做法的真实效用增量；不留用时增量为0，锁后两批各16次实试。等成本比较中的前三次分别是诊断、目标整套确认、目标整套复试；普通组前两次也都练目标，故环境步数可能略有不同。旧V429、V431是少练的参照，不与等成本实验混为一谈。','',
 '|策略|留用数|第三次实践数|三阶段所用步数|每案平均净效用|两批净效用|','|---|---:|---:|---:|---:|']
 for key,name in NAMES.items():
  z=u['arms'][key];rep+=[f"|{name}|{z['kept']}|{z['third_trials']}|{z['steps']:,}|{fmt(z['utility'])}|{fs(z['utility_halves'])}|"]
 rep+=['','|自选读数减对照|每案净差|两批净差|决策不同（好/坏/平）|去一来源范围|','|---|---:|---:|---:|---:|']
 for key,z in u['choice_minus'].items():rep.append(f"|{NAMES[key]}|{fmt(z['mean'])}|{fs(z['halves'])}|{z['different']}（{z['better']}/{z['worse']}/{z['unchanged_outcome_despite_changed_action']}）|{span(z['source_leave_one_range'])}|")
 rep+=['',f"真实的复试净分为零的 {zeros['n']} 个主组案例，过程得益 {fs(zeros['belief']['choice']['log_gain_by_half'])}；相对净分组改 {zeros['choice_minus']['masked']['different']} 个决定，均差 {fmt(zeros['choice_minus']['masked']['mean'])}。总体在实际净分下，事前应对表中至少两种可见方向会给出不同决定的案例为 {ch['t10_action_table_can_differ_on_directions']}，其余即使看到了不同现象也不改变留用。",'',
 '**核对瓶颈：分清型态，是否就分清了行动价值？** 用第一批16次事后揭晓的型态送入已冻结的同一个价值换算，再用第二批（不重用同一批收益！）算行动变化；两个批次交换再做一次。这是解释环节的诊断，不是可部署的策略或理想最优。',
 f"- 两个方向分别改变 {cx[0]['action_changes']} / {cx[1]['action_changes']} 个决定，净效用差 {fmt(cx[0]['action_delta'])} / {fmt(cx[1]['action_delta'])}。相对只听终分，试后估值均方误差改善 {fs(ch['value_mse_improvement_by_half'])}（负号表示更差）。",
 f"- 按第一批型态A/B分组，第二批的目标真实平均净值 {fs(cx[0]['future_mean_by_type'])}；换批 {fs(cx[1]['future_mean_by_type'])}。这是分组关联，不把某种轨迹当原因或好坏标签。",
 f"- 次要原一致组 {s['n']} 案，过程预测对数得益 {fs(s['belief']['choice']['log_gain_by_half'])}，相对同模型只给终分的行动净差 {fmt(s['choice_minus']['masked']['mean'])}；主组中按原V431会申请复试的只有 {u['requested431']} 案，是小子组。所有原有争议（包括不启动本法的非双平案）{o['all_original_disputes']['n']} 案，整套方法减普通补练为 {fmt(o['all_original_disputes']['choice_minus_ordinary'])}。",'',
 '## 运行、首次失败和边界','',
 f"新网络 {fh['net_parameters']:,} 参数，在 {fh['train_roots']:,} 个独立任务根的 {fh['train_rows']:,} 条历史旋转组合上训练 {fh['epochs']} 轮（其中原争议层 {fh['train_primary_roots']} 个根）。独立根折 {fh['diagnostics']['D_cal']['roots']} 用来估计方向证据强度和行动换算，温度系数 {fh['temperature']:.3f}；旧历史C库仅作新模块的外部检查，不作为全系统盲测。训练和校准用时 {fh['seconds']:.1f} 秒。首次现场出表出现五种分数×四类读数广播维度错误，未跑到任何V432复试。首次 {support['old_capture_files']} 份部分/完成窗口轨迹和异常原样保留。只修部署出表的行乘法，60个单元对标量公式误差 {support['max_abs_error']:.1g}。权重和对照完全不改；正式报告的是不同根、不同种子的第二批，不掺第一次数据。",
 f"独立替换现场按固定8来源×64窗×两轨实际调度 {o['counts']['ordinary']:,} 个普通任务，合计 {o['physical']['episodes']:,} 个物理回合、{o['physical']['steps']:,} 步；现场 {o['wall_seconds']/60:.1f} 分钟。预报新过程问题和应对表累计 {o['new_cpu_for_precommit_seconds']:.2f} 进程CPU秒（不等于完整训练或每组实际总CPU）。三种过程对照与同模型只给净分的环境步逐案相等。两个评估批衡量后续重复过程，不等于真实因果判定、跨地图迁移或通用自我改进。",
 '', '[数学和事前方案](PROTOCOL.md) · [公式](MODEL.md) · [逐案小例](CASE.md) · [全部主组逐案表](primary_cases.tsv) · [完整数值](result.json) · [轨迹和成本核对](blind2/audit.json) · [部署错误与修正](CORRECTION.md)']
 alt=rd(P/'historical_questions.json');ac=alt['groups']['primary_previous_dispute'];po=rep.index('## 运行、首次失败和边界')
 rep[po:po]=['## 只改“选哪一个问题”，够不够？（旧历史附加对照，不混入现场）','',f"同一模型在看旧C库的实际复试之前，也可把选题目标改为“预计能减少多少行动损失”，而非“最能分清型态”。在原争议层 {ac['roots']} 个根的 {ac['rotations']} 条轮转记录中，两准则只在 {ac['different_question']} 条上选了不同问题，实际只导致 {ac['different_action']} 次动作不同，涉及 {ac['different_action_roots']} 个根；后续实测改好/改坏/持平为 {ac['actual_better']}/{ac['actual_worse']}/{ac['same_after_change']}。即使允许问任何一个候选通道，在已发生净分下按冻结模型有可能改变动作的也只有 {ac['any_question_could_change_action_on_actual_score']} 条。它不能证明价值导向选题一般无用，只说明在这套既有价值换算中换选题公式并没有解除限制。见[比较规则](HISTORICAL_QUESTION_COMPARISON.md)及[旧库数值](historical_questions.json)。",'']
 with (OUT/'RESULT.md').open('x',encoding='utf8') as f:f.write('\n'.join(rep)+'\n')
 cs=rd(P/'cases.json');out=['# V432｜一场复试如何影响看法与行动','这些案例按采集顺序选取每类第一条未展示案例。0=保留原法，1=留用改法。型态A/B是历史学得的描述，不是好坏或真因。','']
 for name,r in cs.items():
  v=r['views']['choice'];j=v['j'];m=v['m'];pins=v['pre_by_H_actual'];h1,h2=map(label,r['k_classes']);out+=['## '+name,f"来源 {r['i']}，窗口 {r['w']}，{r['k']}，案 {r['u']}，数字根 {r['root']}。试前自选动作首次不同后第{j//8+1}步、通道{j%8+1}。A/B两种猜想对低、同、高、缺读的事前分布（百分数）分别为 {[round(100*p,1) for p in v['raw_pre_probs'][0]]} 和 {[round(100*p,1) for p in v['raw_pre_probs'][1]]}。",
  f"真实净分 {r['net']:+d}，实测为「{desc(m)}」。只看净分时B的概率 {r['prior']:.4f}，再看这一读数后 {v['post']:.4f}。在实际净分下封存的决策表（低、同、高、缺读）是 {v['menus']}，实际按表执行 {v['A']}；遮住读数的对照作出 {r['actions']['masked']}，普通补练作出 {r['actions']['ordinary3']}。后续两批16次测出的过程型态是 {h1}/{h2}，目标对原法的总净分分别为 {round(r['later'][0]*16):+d}/{round(r['later'][1]*16):+d}。"]
  out+=['']
 with (OUT/'CASE.md').open('x',encoding='utf8') as f:f.write('\n'.join(out)+'\n')
 print('RESULT.md',u['n'],u['choice_minus']['masked']['mean'],ch['log_gain_by_half'])
if __name__=='__main__':main()
