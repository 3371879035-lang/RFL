"""Create a readable, native-grounded result with local relative links and per-source contrasts."""
from pathlib import Path
import json,csv
D=Path(__file__).resolve().parent
def j(n):return json.loads((D/n).read_text(encoding='utf-8'))
def put(n,s):
 with (D/n).open('x',encoding='utf-8',newline='\n') as f:f.write(s+'\n')
def tab(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join('---' for _ in head)+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])
def n(v):return format(v,',d')
def sg(v):return f'{v:+d}' if v else '0'
def main():
 p=j('run1/readback/summary.json');r=j('rate1/readback_facts2/summary.json');f=j('fact1/readback_facts2/summary.json');L=j('lesson1/readback/summary.json');LS=j('lesson1/summary.json');rr=j('run1/recall_effect/summary.json');last=j('run1/train_end.json');ex=j('run1/exit.json');allroutes=sum(v['physical_routes'] for v in ex['cost'].values());phys=sum(v['physical_terminal_steps'] for v in ex['cost'].values());preview=sum(v['physical_preview_steps'] for v in ex['cost'].values());kinds=['U','T'];arms={'inquire':'主动调查','uniform':'随机成对','practice':'成套补练'}
 def pol(k,a,tag='current'):return p['policies'][f'blind/{k}/{a}/{tag}']
 def opp(k,a,t):return p['opportunity'][f'{k}/{a}/{t}']
 def flow(k,arm):return L['actions'][k+'/'+arm]
 def pair(k,tag):return r['paired'][k+'/'+tag]
 def filt(k):return p['revisions'][k+'/inquire']
 def fl(k):return f['questions'][k+'/active']
 out=['# V393｜反馈能改变下一步；这些改变是否值得，必须另测','',f'主试验完成 {last["seconds"]/60:.2f} 分钟的有反馈交互练习，共 {last["waves"]} 波；独立整套试用之后，再在三个未用于选择的面板运行冻结方案。对象是同时追求按时交付和设备完好的**热调度**模拟器，8 个既有来源各有 U、T 两份历史，不是16个独立任务，也不是追逐地图的算法总排名。','',
 '最关键的发现是：在另起点真正存在更好合法动作的154次机会中，130次四个解释原先都首选了同一个动作。仅靠反馈给它们调权，无法推翻共同的动作排序；让一套从真实正反例单独学出的模型发言，则有机会推翻，但也会误改。[一个成功例、一个共同误判、适用边界及实测](WHY_FEEDBACK_STALLED.md)。','','## 1. 它改了什么，不只看分数','旧行为在部分起点压根没有推荐正确的请求。这次为每个未被推荐的合法请求分别建模：在哪些可观察条件下，亲自改试的结果比旧动作好或坏。没有实际试过的动作不填标签；普通任务的失败只提醒随后去哪里调查。模型从真实的正例、反例形成相互竞争的适用条件，先写下问题和预测，再买同起点的旧/新行动。早期路线和后续反应作为整体再试，允许保留旧行为。','',
 tab(['学习历史','整套盲测比较数','原选项全不能改善的机会¹','末代主动调查在其中救回','所有无改善空间的可达机会中改坏','完整方案相对旧行为：改善 / 变差 / 净差','独立试用所选方案净差'],[(k,n(pol(k,'inquire')['n']),opp(k,'inquire','missed_menu')['n'],opp(k,'inquire','missed_menu')['help'],str(opp(k,'inquire','no_gain_available')['hurt'])+' / '+n(opp(k,'inquire','no_gain_available')['n']),f"{pol(k,'inquire')['help']} / {pol(k,'inquire')['hurt']} / {sg(pol(k,'inquire')['relative'])}",sg(pol(k,'inquire','selected')['relative'])) for k in kinds]),'',
 '¹ 固定旧先手；实际走过四个合法后续才知道其中有更好动作、而旧菜单里一个都不行。这个事后定义仅用于评估，不给行动者。整套行动和固定先手是不同问题，不把局部救回数当作整套净收益。净差是相同任务上加总的有符号效果，不是成功率；原有目标被丢失记−1，不丢且新增目标记+1，否则0，一次组间差可为2。','',
 '练习中，主动调查对已实试动作重新估值后，U 有 '+n(filt('U')['changed_selected'])+'、T 有 '+n(filt('T')['changed_selected'])+' 条记录的择行动作不同。它们是已见记录，不是这么多独立泛化成功。把冻结状态的普通任务失败提醒拿掉而保留已经学到的条件和随机数：在可精确还原的练习快照里，U 的第一条问题改变 '+str(rr['results']['U']['top_changed'])+'/'+str(rr['results']['U']['waves'])+' 次，T 为 '+str(rr['results']['T']['top_changed'])+'/'+str(rr['results']['T']['waves'])+' 次。这是“提醒改变提问”的直接对照，不是重训无记忆。','',
 '## 2. 亲自试过，和把旧经验再复习一遍','四个可检验的事实模型分别保留/屏蔽较早两步公开经历，并分别预测各动作的终局或旧/新终局之间的变化。模型可以在观测前提问；实际比较提供答案。U/T 主动问题中，分别有 '+str(f['events_tested']['U/active/same_end']['n'])+'/'+str(fl('U')['tests'])+'、'+str(f['events_tested']['T/active/same_end']['n'])+'/'+str(fl('T')['tests'])+' 问的是“新旧终局会不会一样”。它可以是好问题，但预测分歧与对下一步的实际价值并不相同。','',
 tab(['新增96步练习；独立新面板，整套行为','U 净差（改善 / 变差）','T 净差（改善 / 变差）'],[(name,*(f"{sg(pair(k,key)['net'])}（{pair(k,key)['better']} / {pair(k,key)['worse']}）" for k in kinds)) for name,key in [('主动新实走 vs 匹配的旧经验复习','replay_active vs archive_more'),('随机新实走 vs 匹配的旧经验复习','replay_uniform vs uniform_archive_matched')]]),'',
 '原代码的旧经验额外复习用了0.0016、新经验复习用了0.0008。发现后保留原件，另做上表的同学习率0.0008对照：从同一权重出发，学习步数、动作和目标、已见标签数及独立校准反馈匹配。这里只说明在该面板上学习内容如何影响结果，不是随机反馈普遍比主动调查好。加入更早两步的历史也没有稳定降低留出事实预测误差（详表）。','',
 '## 3. 一次反馈能否帮另一个起点第一次就做对？','配成一对的两个不同起点目标相同、初始预测相似。模型自己把两个目标的九种可观察变化组合成255个可验证的是/否问题，比较两种问法：找四种解释概率分歧最大的；或找如果知道答案、最可能改变下一个具体行动价值的。所有对照有相同动作与实试权利。不用答案的对照也实际买下相同反馈并计费。先提交两种可能回答各应采取的行动，实际试第一个起点，再在第二个起点按收到的回答真实执行。无参数更新，只检验一次反馈能否跨一个不同起点发挥作用。','',
 tab(['历史','问法','不同起点配对数','相对不使用答案，行动变了','其中改善 / 变差 / 结果不变','相对不使用答案净差','试原/新行动的步数²'],[(k,cn,n(v['n']),v['changed'],f"{v['helped']} / {v['harmed']} / {v['changed']-v['helped']-v['harmed']}",sg(v['net_vs_ignore']),n(v['probe_steps'])) for k in kinds for tag,cn in [('decision_value','按下一选择的价值提问'),('disagreement','按预测分歧提问'),('no_answer','买同一反馈但不读答案')] for v in [flow(k,tag)]]),'',
 '² 这是获得配对反馈的逻辑终局步；共用的预览、真实下一任务、事后完整比较另记。改成不同动作不一定改善。用一条实际反馈调整相似局势中各解释的可信度，是这次明确接受检验的迁移假设，并非已知因果规律。','',
 '## 结论边界','不替换项目控制器，不把“有时救对了”或“确实修改了下一步”写成普遍优于补练，也不把负数写成对强化反馈学习方向的否定。这里检验的是历史 → 候选解释 → 自选实践 → 修改判断 → 后续行动。仍缺少的是能把本次辨别出的规律可靠迁移到下一局，而不是做更多次数的分数排名。','',
 '[每种方法及代价](TABLES.md) · [逐来源盲测 CSV](by_source.csv) · [行动条件模型](MODEL.md) · [事实网络与实践](FACT_PRACTICE.md) · [下一步反馈价值公式](NEXT_CHOICE.md) · [实测结局](lesson1/readback/summary.json)']
 put('RESULTS.md','\n'.join(out))
 ts=['# V393 数据与复核入口','',tab(['历史','等权方法 / 完整策略','初始','约10分钟','约20分钟','末代','试用后选择','保持旧先手末代','只改先手末代'],[(k,cn,*(sg(p['trajectory'][f'{k}/{a}/{st}']['relative']) for st in ('initial','time_600','time_1200','frozen')),sg(pol(k,a,'selected')['relative']),sg(pol(k,a,'fixed')['relative']),sg(pol(k,a,'earlyonly')['relative'])) for k in kinds for a,cn in arms.items()]),'',
 tab(['历史','方法','发现期真实新动作比较','实测改善','实测变坏','终局+预览步¹','练习期间普通首次任务','实际首次相对旧行为净差'],[(k,cn,n(y['literal_tests']),n(y['better']),n(y['worse']),n(z[k+'/'+a+'/bought_steps']+z[k+'/'+a+'/preview']),n(t['n']),sg(t['relative'])) for k in kinds for a,cn in arms.items() for y,z,t in [(p['query'][f'discover/{k}/{a}'],p['costs']['discover'],p['first_attempts'][f'{k}/{a}'])]]),'','¹ 成套补练一次可以买同一路线多个真实动作，允许额相同不等于实际花费相同。这里只列发现期，全部练习各阶段/试用/盲测均保留在原JSON。初始历史生成费用未折入，不能将相对收益直接说成收回全部成本。','',
 tab(['历史','事实网（未增加新实践）','未推荐动作 / 事实9事件平均Brier（低优）','仅预测旧新终局是否相同的Brier'],[(k,nm,f"{q['sq_all']/(9*q['n']):.6f}",f"{fq['sq']/fq['n']:.6f}") for k in kinds for nm in ['present_marginal','present_paired','remember_marginal','remember_paired'] for q,fq in [(f['forecasts'][f'{k}/before/{nm}'],f['event_brier'][f'{k}/{nm}/same_end'])]]),'',
 tab(['历史','一步提问','理论之间本可选不同动作','有正的预计决策价值','所问问题两种回答实际指定不同动作','整套相对原后续动作净差'],[(k,arm,q['last_action_disagreement'],q['positive_value_available'],q['answers_differ'],sg(flow(k,arm)['net_vs_old'])) for k in kinds for arm in ['decision_value','disagreement'] for q in [L['questions'][k+'/'+arm]]]),'',
 f'主试验（练习、试用、盲测合计）独立实际运行并去重的配对实验室终局路径 {n(allroutes)} 条，含 {n(phys)} 终局环境步，另有 {n(preview)} 前缀步；普通连续任务另记。事实实验合计 {n(f["physical"]["physical_routes"])} 条、学习率匹配的新面板 {n(r["physical"]["physical_routes"])} 条、一步教学 {n(L["physical"]["physical_routes"])} 条。各试验并行时长不相加。环境步、同根动作、同来源的U/T均不是独立科学样本。','',
 '可追溯的失败：首个事实读数程序错误要求自然续跑的每一步都有显式提交回执，实际上完整轨迹有全步动作、请求回执只覆盖主动提交的最多5步；留下两个原失败日志，按正确协议读相同原始记录，未重跑环境。一步教学首次接线漏导入结果计分函数，在第一次下游实践后退出；保留整个目录[失败接线](lesson_wire1/exit.json)，只修导入并在另一命名空间通过接线后才做正式实验。严格比较的学习率修正见[RATE_NOTE](RATE_NOTE.md)。',
 '', '[主盲测与训练代价](run1/readback/summary.json) · [去掉失败提醒](run1/recall_effect/summary.json) · [事实预测与提问](fact1/readback_facts2/summary.json) · [学习率匹配](rate1/readback_facts2/summary.json) · [一次反馈真实尝试](lesson1/readback/summary.json) · [下一步的具体例子](lesson1/summary.json) · [历史歧义](prefix_history/summary.json)']
 put('TABLES.md','\n'.join(ts))
 with (D/'by_source.csv').open('x',encoding='utf-8-sig',newline='') as out:
  wr=csv.writer(out);wr.writerow(['source','history','held','main_active_vs_old','main_random_vs_old','practice_vs_old','selected_active_vs_old','active_rescue','old_menu_missed','replay_active_vs_matched_archive','replay_uniform_vs_matched_archive','one_lesson_pairs','value_changed','value_helped','value_harmed','disagreement_changed','disagreement_helped','disagreement_harmed'])
  for i in range(8):
   e=j(f'run1/readback/{i}.json');v=j(f'rate1/readback_facts2/{i}.json');l=j(f'lesson1/readback/{i}.json')
   for k in kinds:
    pr=e['policies'];m=e['opportunity'][k+'/inquire/missed_menu'];a=l['actions'][k+'/decision_value'];b=l['actions'][k+'/disagreement'];wr.writerow([i,k,pr[f'blind/{k}/inquire/old']['n'],*(pr[f'blind/{k}/{tag}/current']['relative'] for tag in arms),pr[f'blind/{k}/inquire/selected']['relative'],m['help'],m['n'],*(v['paired'][k+'/'+name]['net'] for name in ['replay_active vs archive_more','replay_uniform vs uniform_archive_matched']),a['n'],*(a[f] for f in ['changed','helped','harmed']),*(b[f] for f in ['changed','helped','harmed'])])
if __name__=='__main__':main()
