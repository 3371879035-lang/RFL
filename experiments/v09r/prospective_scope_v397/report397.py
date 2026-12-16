"""Build human-readable tables from completed physical readouts. No model fitting, score-based filters, or reruns."""
from pathlib import Path
import csv,json
P=Path(__file__).resolve().parent
def J(x):return json.loads(x.read_text(encoding='utf8'))
def main():
 a0=P/'run1';b0=P/'second2';aa=a0/'readout';bb=b0/'readout_v2c';ep=b0/'intervention_prediction';A=J(aa/'all.json');B=J(bb/'all.json');E=J(ep/'all.json');M=A['metrics'];Q=B['metrics'];AE=J(a0/'exit.json');BE=J(b0/'exit.json');C=J(a0/'start.json')['cfg'];CE=J(b0/'start.json')['cfg'];AR=J(a0/'reloaded/results.json')['counts'];BR=J(b0/'reloaded_by_action/results.json')['counts'];assert AE['complete'] and BE['complete']
 lines=[];w=lines.append
 def table(keys,rows):
  w('| '+' | '.join(keys)+' |');w('|'+'---|'*len(keys))
  for r in rows:w('| '+' | '.join(str(q) for q in r)+' |')
  w('')
 def tableA(sec,rows,ms):
  table(['策略/方式（U、T 分列）']+ms,[[k+'/'+name]+[M[sec][k+'/'+name][m] for m in ms] for name in rows for k in ('U','T')])
 def avg(x,key):return x[key]/x['n']
 w('# V397：实践记录与结果');w('主研究不是以前的追逐地图五组赛。数值均来自同一个可重置的热调度环境；U/T 共享来源，不能把两列或每个分叉当成独立训练种子。正、负都是外部可观测效用单位，相对于指定的对照，不是胜率。');w('')
 w('## A：30 分钟在线实践，下一次先试哪一处？')
 w(f"正式实际实践 {AE['practice_seconds']/60:.2f} 分钟（{AE['waves']} 波），含建模初始化和试用/盲测的总墙钟 {AE['wall_seconds']/60:.2f} 分钟。8 个来源并行，三种策略都正常学习。")
 w('inquire=失败定向+自选见证；yoked=同一来源、改法但随机见证；practice=事前安排练习。active_choices 是有至少两个可选新局面的主动调查次数；changed_witness_if_read 对比同票在本次反馈不产生任何传递时的近邻。hypothesis 指四个整套程序中模型会优先采用哪个。improved/worsened/net 是新见证实际执行的改前、改后判断之差。')
 tableA('experience',['inquire','yoked','practice'],['n','trigger','active_choices','changed_witness_if_read','source_helps_not_witness','changed_hypothesis','improved','worsened','net','post_relative_repeat'])
 w('**同一批未见起点，训练时点与部署效果（比自然延续）。** 自然延续保持原早期请求及现场默认后续；固定后处理、原管线、上一轮强对照都实跑。阶段快照在同一套盲测上比较，不中途看盲测选代。')
 tableA('blind',['natural','fixed_live','original','old_constant','inquire/initial','inquire/minute_10','inquire/minute_20','inquire/last','inquire/no_message','inquire/purchase_mix','inquire/direct','inquire/global','inquire/retained','inquire/selected','yoked/last','yoked/selected','practice/last','practice/selected'],['n','net','help','harm','net_old'])
 w('**对原有成果的代价。** 事后按原方案本来是否满足目标分层；不是让模型提前看终局。')
 tableA('by_incumbent',[t+'/'+u for t in ('inquire/last','inquire/selected','practice/last') for u in ('natural_goal_met','natural_goal_missed')],['n','net','help','harm'])
 w('**分布分开有没有用？** 固定同一套条件网络和替代动作，分别用普通任务的原终局分布和购入调查的原终局分布混合。NLL/MSE 越小越好；知道真实原终局只作不可部署的诊断。')
 table(['历史','合法非原路分叉数','普通/购入 终局NLL','普通/购入/已知原终局 效应MSE','普通/购入预测 / 实测改前段总效应','最后候选−购入混合的盲测效用'],[[k,c['n'],f"{avg(c,'nll_natural'):.4f} / {avg(c,'nll_bought'):.4f}",' / '.join(f"{avg(c,t):.4f}" for t in ('mse_natural','mse_bought','mse_c_known')),f"{c['natural_predictions']:.1f} / {c['bought_predictions']:.1f} / {c['true_early']}",M['cmp'][k+'/inquire:inquire/purchase_mix']['net']] for k in ('U','T') for c in [M['calibration'][k+'/inquire']]])
 w('## B：真正买一项新后续动作，再去别处试完整方案')
 w('从 A 的第 16 代及前 24 波实践、上一轮前 32 波实践开始。无 A/B 试用或盲测样本回流。实际额外开四项动作，用同一网络的正确绑定/只看公开回执/错绑/等概率四种提问；它们共享训练事实，不能据此说比较了四次独立训练。')
 table(['历史/提问','对数','源处比原四项都好','见证比原四项都好','源处/见证新增效用（最佳可用菜单）','最后推荐 净效用','不读本次事实','全抄源处赢家'],[[k+'/'+s,c['n'],c['source_above_first'],c['witness_above_first'],f"{c['source_added_value']} / {c['witness_added_value']}",c['learned'],c['no_source'],c['copy_source']] for k in ('U','T') for s in ('ground','public','swapped','random') for c in [Q['query'][k+'/'+s]]])
 w('配对的净差为正确绑定减对照；“推荐”是在买到新答案后写下并在另一处实际尝试的整套程序。')
 table(['历史/对照','换了问题/总数','源处净差','未见见证执行同一问题的净差','整套推荐净差','推荐改善 / 变差'],[[k+'/'+s,f"{c['which_changed']} / {c['n']}",c['source_net'],c['witness_net'],c['nominated_net'],f"{c['nominated_help']} / {c['nominated_harm']}"] for k in ('U','T') for s in ('public','swapped','random') for c in [Q['paired'][k+'/'+s]]])
 w('**解释原处 vs 判断经验能否外推。** 对每票的均匀随机新动作计分（选择不受其预测影响）。预测的是相对“该早期分支自己的默认后续”的实际干预增量，而非已经知道的原终局本身；均方误差越低越好。')
 table(['历史/样本','票','真实动作有影响','效应MSE 正绑/公开/错绑/恒猜没影响','源处真正有益、在见证没益 / 源处有益','照抄源处真实增量到见证MSE / 见证自己的行动前预测MSE'],[[k+'/'+lab,c['n'],c['nonzero'],' / '.join(f"{avg(c,t):.4f}" for t in ('ground_MSE','public_MSE','swapped_MSE','always_no_effect_MSE')),f"{c['source_positive_fails_at_witness']} / {c['need_better']}",f"{avg(c,'copied_source_MSE_at_witness'):.4f} / {avg(c,'pre_witness_MSE'):.4f}"] for k in ('U','T') for lab in ('all','branch_diff','branch_same') for c in [E['accumulated'][k+'/'+lab]] if c['n']])
 w('**盲测：先看执行回执再应对；是否应该连前半段也改？** 早期分叉效应 = 换早期、保持默认晚期相对自然；其余增量 = 在该早期分支改后续的实际增量。warm_respond 只用两份旧实践档案；respond 多了本轮实试以及随之而来的优化步，所以差异不是单独的“数据 vs 计算”消融。respond 与 precommit 使用完全相同的最终网络、保持原早期，只在能否看到现场回执后再决定上有区别；回执包含当前可执行的默认动作。')
 table(['历史/策略','任务','比自然延续','帮 / 害','改了早期请求','早期分量 / 后续分量','比旧常量策略'],[[k+'/'+s,c['n'],c['rel_natural'],f"{c['help']} / {c['harm']}",c['early_changed'],f"{c['net_early_component']} / {c['future_extra']}",c['rel_old_constant']] for s in ('natural','legacy','old_constant','prior_r','scope16','precommit','warm_respond','respond','achieved','empirical','unverified_max','selected') for k in ('U','T') for c in [Q['blind'][k+'/'+s]]])
 w('B 的全程序选择（每个来源/历史算一次）：'+str(Q['adoption'])+'。盲测没有反过来改变选择。')
 w('');w('## 复核与成本')
 for lab,j,a in [('A',A,AE),('B',B,BE)]:
  c=j['cost'];w(f"- {lab} 记录的完整行动及共同参照合计：{c['episodes']:,} 回合，{c['steps']:,} 步（去除共享重复请求）。另有上游筛选 {c['up/screened']:,}，前缀预览 {c['physical_preview_steps']:,} 步，不能混作独立训练样本。"+(f" B 正式总墙钟 {a['elapsed']/60:.2f} 分钟。" if lab=='B' else ''))
 w('- A 每种调查方式逻辑上支付的两地完整测试步数（包括其可共享的同一动作）：'+str({k:v for k,v in A['cost'].items() if k.endswith('case_steps')})+'。B 各提问方式的每次实际源/见证新增路径步数见原始 readout 的 cost；跨臂能复用的不重复执行。')
 w('- 从落盘模型只喂公开输入重建实际发出的请求：A '+str(AR)+'；B '+str(BR)+'。B 首次逐编码严格比较失败；33 个程序编码在“用默认”和“显式请求该默认动作”之间不同，真实发送动作和对应的原始路径均相同。保留该次失败与逐路径读数，不宣称编码逐字一致。这里只验证实际推断与保存一致，不能将程序核对当成总体科学确认。')
 w('- 未完成接线/存量读数错误均保留：A 首次因目录常量冲突在工作开始前中止；第二个演练在盲测因局部 Python 导入遮住 torch 而中止，保留已执行训练。B 第一演练因多余位置参数失败；修正后的第二演练完成。B 的前两版只读观察器又因路径与效用差共用变量而失败；最终观察器直接读原始首次成功运行的轨迹，未重跑环境。')
 w('- 优先证据文件：run1/readout/all.json、second2/readout_v2c/all.json、second2/intervention_prediction/all.json、run1/reloaded/results.json、second2/reloaded_by_action/results.json；逐来源见 BY_SOURCE.csv。')
 with (P/'RESULTS.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
 with (P/'BY_SOURCE.csv').open('x',encoding='utf-8-sig',newline='') as f:
  wr=csv.writer(f);wr.writerow('source history A_blind_roots A_pairs A_changed_witness A_judgment_net A_initial A_10m A_20m A_last A_selected A_yoked_last A_practice_last B_blind_roots B_queries B_questions_changed_vs_public B_source_net_vs_public B_same_question_witness_net_vs_public B_nominated_net_vs_public B_effect_mse_ground B_effect_mse_public B_precommit B_respond B_earned_early B_unverified_max B_selected'.split())
  for i in C['sources']:
   m=J(aa/(str(i)+'.json'))['metrics'];n=J(bb/(str(i)+'.json'))['metrics'];ef=J(ep/(str(i)+'.json'))
   for k in ('U','T'):
    ga=m['experience'][k+'/inquire'];qa=n['paired'][k+'/public'];er=ef[k+'/all'];ab=m['blind'];bn=n['blind'];wr.writerow([i,k,ab[k+'/natural']['n'],ga['n'],ga['changed_witness_if_read'],ga['net']]+[ab[k+'/inquire/'+q]['net'] for q in ('initial','minute_10','minute_20','last','selected')]+[ab[k+'/'+q+'/last']['net'] for q in ('yoked','practice')]+[bn[k+'/natural']['n']]+[qa[q] for q in ('n','which_changed','source_net','witness_net','nominated_net')]+[avg(er,q) for q in ('ground_MSE','public_MSE')]+[bn[k+'/'+q]['rel_natural'] for q in ('precommit','respond','achieved','unverified_max','selected')])
if __name__=='__main__':main()
