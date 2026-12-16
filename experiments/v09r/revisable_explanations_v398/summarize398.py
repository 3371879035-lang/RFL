"""Human-readable paired readout; separate studies and exposures; no fitting or policy selection."""
from read398 import P,J,K
from pathlib import Path
import csv,json
def nums(n):
 if type(n) is float:return f'{n:.5f}'
 return str(n)
def md(title,heads,rows):
 return '\n\n### '+title+'\n\n| '+' | '.join(heads)+' |\n|'+ '|'.join('---' for _ in heads)+'|\n'+'\n'.join('| '+' | '.join(nums(n) for n in r)+' |' for r in rows)
def main():
 a,b,c=[J(P/r/'readout/all.json') for r in ['run1','program1','trust1']];V=[J(P/'coverage'/(n+'.json')) for n in ['A','B']]
 aa,bb,cc=[i['metrics'] for i in [a,b,c]];aw=J(P/'run1/practice_end.json');ex=J(P/'run1/exit.json');eb=J(P/'program1/exit.json');br=J(P/'program1/portable/inventory.json');mt=[]
 def metric(j,k,t):return j[k+'/'+t]
 def row(j,k,t,h):o=metric(j,k,t);return [k,t]+[o[n] for n in h]
 def avg(j,k,t):o=metric(j,k,t);return o['factual_loss']/o['n']
 txt='# V398 已执行的三项测量\n\nU 与 T 是配对来源中的两条历史，不是两批各自独立的训练种子。所有效用均为同一情境同一起点下的实试后果；不是胜率。完整路径先实试，再用独立起点评估；原始负结果保留。大批分叉和同一起点的反事实都不计作独立种子。\n'
 txt+=f"\nA：8 个既有来源并行，本轮新实践 {aw['seconds']/60:.2f} 分钟、{aw['waves']} 波（含过程整套试用）。端到端含初始化及最终评估 {ex['wall_seconds']/60:.2f} 分钟。B：另 8 个来源、每来源 4 批普通记忆，10 批真实追加调查，一次整套试用、两批未见评估；独立原生运行耗时 {eb['seconds']/60:.2f} 分钟，与 A 时间重叠，不相加。C：分阶段连续读取 A 的真实反馈；权重仅拟合前 0–39 波；纳入第 72 波起尚未出现的实践起点，不增加训练回合。"
 txt+=md('A：实试反例是否改善同一第三处',['历史','调查依据','实际票','可选见证>1','与随机不同','见证推翻照搬','相对只看来源的平均预测改善'],[[k,t,*(o[n] for n in ['n','multiple','different_from_rand','strict_counterexample']),o['factual_gain']/o['n']] for k in K for t in ['usefulness','discovery','random'] for o in [metric(aa['inquiry'],k,t)]])
 txt+=md('A：同一第三处，不换题、不删损害',['历史','对照（相对）','票数','改变程序','实际更好','实际更差','累计净效用','平均事实误差减少'],[[k,t,*(o[z] for z in ['n','changed','help','harm','net']),o['predict_gain']/o['n']] for k in K for t in ['source','base','geometry','pooled','swapped','discovery','random','repeat_source'] for o in [metric(aa['paired'],k,'usefulness:'+t+'/all')]])
 txt+=md('A：完整策略相对默认的独立盲测',['历史','策略','起点','净效用','更好','更差','相对旧固定策略','有改进机会','抓住机会'],[row(aa['blind'],k,t,['n','net','help','harm','rel_old','possible','attained']) for k in K for t in ['natural','old_constant','old_neural','ordinary','usefulness','discovery','random','initial','minute_10','minute_20','last','retained','selected']])
 txt+=md('B：试了陌生后续动作后，同一第三处怎样',['历史','策略','起点','净效用','更好','更差','有改进机会','抓住机会','实际动作差预测 MSE'],[row(bb['third'],k,t,['n','net','help','harm','reach_opportunity','got_best'])+[avg(bb['third'],k,t) if t!='old_neural' else '未记录'] for k in K for t in ['keep','old_neural','source','before','flat','value','ground','random','conditional','wrong_answer']])
 txt+=md('B：谁真的因为额外反馈改变选择',['历史','比较','起点','物理动作改变','实际更好','实际更差','累计净差','实际动作差预测 MSE 减少'],[[k,t,*(o[z] for z in ['n','changed','help','harm','net']),o['predict_gain']/o['n']] for k in K for t in ['value:before','value:wrong_answer','value:random','value:ground','value:flat','conditional:value'] for o in [metric(bb['paired'],k,t+'/all')]])
 txt+=md('B：整套试用后冻结、另起点评估',['历史','保留方式','起点','净效用','更好','更差','相对原神经先验','相对原反应器'],[row(bb['blind'],k,t,['n','net','help','harm','net_vs_neural','net_vs_old_r']) for k in K for t in ['natural','old_r','neural','value_library','random_library','ground_library','before_library','conditional_library','selected']])
 txt+=md('A/B：事后分解，不能当作模型获得的分数',['实验','历史','同一第三处','有更好动作','完全没有效用差异','有可行改进但所有候选都未提出','已提出可行改进但所用策略未选','已在默认之上改善','误改'],[[n,k,o['n'],o['possible'],o['n']-o['different_outcomes'],o['cover_miss'],o['choice_miss'],o['returned_improvement'],o['harm']] for n,z in zip(['A','B'],V) for k in K for o in [z['aggregate'][k+'/all']]])
 txt+=md('C：冻结信任学习器；同一后续真实结果',['历史','方法','起点','越界概率票','平均事实损失','概率翻转 MSE','效用差 MSE','相对默认净效用','更好','更差'],[[k,t,o['n'],o['invalid'],o['factual_loss']/o['n'],o['prob_loss']/o['n'],o['utility_loss']/o['n'],o['net'],o['help'],o['harm']] for k in K for t in ['base_box','source_box','split_raw','split_box','cond_source_only','learned_const','geometry_cond','swapped_cond','learned_cond'] for o in [metric(cc['method'],k,t)]])
 txt+=md('C：预测变好和行动变好分开',['历史','相对方法','起点','选择变化','实际更好','实际更差','累计净差','平均事实损失减少'],[[k,t,*(o[z] for z in ['n','choice_change','help','harm','net']),o['gain']/o['n']] for k in K for t in ['split_box','learned_const','geometry_cond','swapped_cond','cond_source_only','base_box'] for o in [metric(cc['paired'],k,'learned_cond:'+t)]])
 txt+=md('成本：物理复用与计数',['研究','实际任务/分叉及参考回合','这些回合环境步','上游准备计数（分列，不混加）'],[[s,rec['episodes'],rec['steps'],json.dumps({k:v for k,v in rec.items() if k.startswith('up/')},separators=(',',':'))] for s,rec in [('A（含盲测）',a['cost']),('B（含盲测）',b['cost'])]]+[['C',0,0,'复用 A 已实际跑过的全套分叉']])
 txt+='\n\nA 的逻辑票按各角色分别支付同一源、所选见证、同一第三处；物理轨迹共用时只计一次。B 的额外动作每组每票最多一个。A 与 B 的对照、权益和计算量不同，不能互作分数榜。\n'
 f=P/'RESULTS.md';f.open('x',encoding='utf8').write(txt)
 with (P/'by_source.csv').open('x',encoding='utf-8-sig',newline='') as fl:
  out=csv.writer(fl);out.writerow(['来源','历史','A同第三处票','A实试相对无答案','A盲测策略','B同第三处票','B实试相对无新动作','B盲测策略','C后续票','C相对原修正行动净差','C条件信任相对无见证答案净差','C条件信任相对常数净差'])
  for i in range(8):
   x,y,z=[J(P/n/'readout'/(str(i)+'.json'))['metrics'] for n in ['run1','program1','trust1']]
   for k in K:
    ka=x['paired'][k+'/usefulness:geometry/all'];qq=y['paired'][k+'/value:before/all'];tt=z['paired'][k+'/learned_cond:geometry_cond'];out.writerow([i,k,ka['n'],ka['net'],x['blind'][k+'/selected']['net'],qq['n'],qq['net'],y['blind'][k+'/selected']['net'],tt['n'],z['paired'][k+'/learned_cond:split_box']['net'],tt['net'],z['paired'][k+'/learned_cond:learned_const']['net']])
if __name__=='__main__':main()

