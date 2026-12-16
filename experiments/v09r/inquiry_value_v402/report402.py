from pathlib import Path
from collections import Counter
import json,gzip,sys,hashlib,csv
import numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def rows(p):
 with gzip.open(p,'rt',encoding='utf8') as f:return [json.loads(v) for v in f]
def fl(v):return f'{v:+.5f}'
def main():
 S=j(P/'score1/mechanism.json');z=S['result'];tr=S['training'];au=tr['summary'];h=j(P/'hyp_audit1/evidence.json');r=j(P/'rcpt_audit1/evidence.json');ds=j(P/'dose1/dose.json');port=j(P/'feedback_v402/factual_replay.json');trace=rows(P/'rcpt_audit1/cases.jsonl.gz');epochs=j(P/'run1/practice_end.json');up=Counter()
 for d in (P/'run1').glob('[0-7]/*/cost.json'):up.update(j(d)['upstream'])
 src=list(z['bysource']);learn='learned';ru='exact_uniform';rm=r['all']['roles'];cost=au['cnt'];s=z['stages'];g=z['generated'];tu=j(P/'receipt_tuition1/fit.json')
 txt=[];ln=txt.append
 ln('# V402：失败后该问什么、能否从同分但不同的经过中学到东西？\n')
 ln('同一热过程模拟器，8个来源、U/T两条相关轨道。实际终局相对同扰动实跑的参照：丢了原已保住的目标 −1，不丢且新增所需目标 +1，其他 0；以下终局差不是成功率。模拟器支持从相同公开前缀重新实践，在随机后续上验证，非现实设备或地图排行榜。没有把分数直接当作原因标签。')
 ln('\n## 1. 真实闭环和训练剂量')
 ln(f"在线交互及更新 {au['seconds']/60:.2f} 分钟，{au['waves']} 波；启动、两波试用、六波事前隔离盲测另计，主实验墙钟共 {au['wall']/60:.2f} 分钟。每来源、每轨的信念模型和提问模型分别各做 {ds['dose']['0']['last']['U'][0]} 步优化。")
 ln(f"练习的 {au['normal']['practice']:,} 次普通任务中，{au['failures']['practice']:,} 次真实失败触发调查；{au['normal']['practice']-au['failures']['practice']:,} 次成功只做普通经验学习、不做归因。另有 {tr['ordinary_probe_count']:,} 次普通补充练习。新条件规则的提案在 {tr['discovery_paid']:,} 次实际后段动作尝试中积累证据；不是我们指定一个原因让模型照抄。")
 ln(f"持久默认改法在 {tr['independent_review_count']:,} 个另外取的新局面真实比试。{au['reviewed']} 次整套审议中，{au['adopted']} 次替换，{au['reviewed']-au['adopted']} 次留旧；下一波真的按留下的程序行动。这个门槛管默认行动程序，不声称所有预测器参数均逐步验证才更新。")
 ln('\n## 2. 失败后第一问和整套确认')
 ln(f"{z['ordinary_roots']} 个新普通任务，{z['failures']} 次失败进入诊断，{z['success']} 次成功未进入；每次先用一个独立扰动试两个整方案，再用另一个扰动实试提名的整套方案与原方案，锁定之后才测四个新扰动。每种读法个人调查均计两组配对＋两个实跑参照（6 回合）；步数不假设相等。精确均匀提问是同一局所有合法问题亲自完成后的平均，不是随机抽一次的好坏。")
 ln('|首问 / 反馈读法|相对原方案的未来效用差|相对精确均匀提问|个人平均调查步数|\n|---|---:|---:|---:|')
 for n,zh in [('learned','从历史学提问的行动价值'),('random','一次随机问题'),('exact_uniform','精确均匀提问'),('information','只取方差缩减'),('myopic','预计当下选择收益'),('late_only','只问后段'),('confirm_only','不读第一问，只读整套确认'),('unread','同样付费、两次结果都不读'),('first_only','只读第一问'),('trial_elected','由事前试用选择流程')]:
  tt=z['outcomes'][n];stp=z['personal_cost_steps'].get(n);ln(f"|{zh}|{fl(tt['mean_gain'])}|{fl(tt['vs_uniform']['mean'])}|{stp:.1f}|" if stp is not None else f"|{zh}|{fl(tt['mean_gain'])}|{fl(tt['vs_uniform']['mean'])}|—|")
 ln(f"从历史学来的第一问相对均匀提问：U {fl(z['bytrack']['U']['learned_minus']['exact_uniform']['mean'])}，T {fl(z['bytrack']['T']['learned_minus']['exact_uniform']['mean'])}。读取首问使提名改变 {s['first_changed_nominee']} 局、最终保留改变 {s['first_changed_keeper']} 局；后续独立确认又使确认前后的留下决定不同 {s['last_test_changes_keep']} 局。{s['any_q_changes_which']}/{z['failures']} 局至少两个问题可产生不同留下项，但只有 {s['any_q_changes_value']} 局在实测新扰动上有不同的未来平均效用。所选第一问终局效用相同的有 {s['same_first_observed_utility']} 局。")
 ln(f"从历史中拟合的新条件树被提名 {g['generated_nomination']} 次，最后留下 {g['generated_final']} 次（按整方案身份）；新树相对同首步、关闭后段的平均效用为 {fl(g['new_vs_same_early_off']['mean'])}，不等于学出了普遍因果规律。")
 ln('\n## 3. 增加训练究竟改变了什么？')
 ln('前列：同一批未参与训练的普通局面，从头执行当时真正留下的默认程序；后列：固定最终经历的失败局面及可执行方案，离线把当时选的问题交给当时的解读器，使用已实际跑全的成对路径算未来。后列不是把早期完整系统重新上线。')
 ln('|时间|实际默认效用|实际普通任务达成比例|失败后相对不改的效用|首问相对同一解读器的均匀提问|\n|---|---:|---:|---:|---:|')
 for n in ds['tags']:
  t=z['all_factual']['dose_'+n];v=ds['overall'][n+'/'+n];ln(f"|{n}|{fl(t[0])}|{t[1]:.4f}|{fl(v[0])}|{fl(v[1])}|")
 ln(f"同一批普通新局：最终保留默认 vs 原公开做法 {fl(z['external_deltas']['public']['mean'])}；vs 只用普通经验拟合的默认 {fl(z['external_deltas']['ordinary_only']['mean'])}。后者不是同总交互成本的独立纯 RL 系统。全部提问器×解读器的分工及各来源见 dose1/dose.json。")
 ln('\n## 4. 预测「改哪里有用」与「实际做得好」分开')
 ln('改变较早动作、改变较晚应变、二者交互、模型从历史拟合的替代后段规则，这四种可非互斥，也都可能不适用；整方案相同的别名先合并。预测的是这些可实试干预在后续扰动的有符号效应，而非过去失败的原因份额。监督来自第三次实际实践后与之前预测的误差变化。')
 xx=h['agg'];ln(f"独立新任务 {sum(h['normal'].values())} 个，{xx['n']} 次失败，每局另取6个新扰动。下表的误差是对六次实际效应均值的均方误差，越低越好；其与交叉半样本校正的误差相比，对读法之间的差量相同。")
 ln('|如何提问|第一问后效应误差|整套确认后误差|未来效用相对原方案|\n|---|---:|---:|---:|')
 for n,lab in [('explanation','用实际历史训练，让解释更准确'),('covariance','按条件效应的模型方差缩减'),('practical','按行动价值学提问'),('exact_uniform','精确均匀提问'),('confirm_only','忽略首问')]:
  ex=xx['roles'][n];ln(f"|{lab}|{ex['rawloss1']:.5f}|{ex['rawloss2']:.5f}|{fl(ex['val'])}|")
 ln('\n## 5. 针对「同分不等于同一段经历」改了反馈入口')
 ln(f"原模型虽读取导致失败的原始轨迹，却把随后亲自对比两个改法得到的回执压成一个效用差。前72波已付费训练档案中，{sum(v['pairs'] for v in tu):,} 个可行配对来自 {sum(v['roots'] for v in tu):,} 个真实失败局；其中 {sum(v['equal_scores_distinct_trace'] for v in tu):,} 个配对终局效用相同，实际公开轨迹却不同。这些配对不是独立样本。新增读法从两个实试的状态、实际交付动作、请求及二者何时分岔，学习哪种差异可能适用于未来；不读隐藏状态。保留同数据训练的标量校准器、同参数维数只展开标量的对照，以及原读法。")
 ln(f"第三个独立队列：{sum(r['normal'].values())} 个正常任务，{r['all']['n']} 次失败，{r['zero_score']['n']} 次首问终局同效用，其中 {r['zero_distinct']['n']} 次仍有不同公开轨迹。所有读法问**同一**问题；真实试验提名的整项、独立确认、再锁定。")
 ln('|首问回执读法|预测误差（所有失败）|预测误差（同效用、不同经过）|全部未来效用差|同效用、不同经过的未来效用差|\n|---|---:|---:|---:|---:|')
 for n,lab in [('original_scalar','原始标量'),('calibrated_scalar','重新校准的标量'),('matched_capacity_placebo','等维标量扩展'),('real_facts','实际经过＋标量')]:
  aa=r['all']['roles'][n];bb=r['zero_distinct']['roles'][n];ln(f"|{lab}|{aa['mse']:.5f}|{bb['mse']:.5f}|{fl(aa['gain'])}|{fl(bb['gain'])}|")
 f0=rm['fact_vs_calibrated_scalar'];ln(f"对同数据的标量校准器：多读此次实试经过，使 {f0['nom_different']} 次提名不同、{f0['keep_different']} 次最终决定不同；四个后续扰动中累计 {f0['truly_executed_different']} 条实际执行轨迹不同。实测净效用差 {fl(f0['gain'][0])}，获益/受损/相同 {f0['gain'][1:]}。")
 slices={}
 for nm,sign in [('benefit',1),('harm',-1)]:
  v=next((x for x in trace if x['dy']==0 and x['trace_changed'] and sign*(x['gain']['real_facts']-x['gain']['calibrated_scalar'])>0),None)
  if v:slices[nm]=v;left,right=v['first'];ln(f"同效用且经过不同的{'有利' if sign==1 else '不利'}实例（读取顺序中首个符合条件者，不用于统计）：来源 {v['source']}{v['k']}，根 {v['root']}，比较槽位 {left}/{right}，实际终局比特 {v['terminal_pair']}；标量提名/最后留下 {v['nom']['calibrated_scalar']}/{v['kept']['calibrated_scalar']}，事实读法 {v['nom']['real_facts']}/{v['kept']['real_facts']}，后续分别比原方案 {fl(v['gain']['calibrated_scalar'])}/{fl(v['gain']['real_facts'])}。")
 ln('\n## 6. 成本、交付和边界')
 for k,v in cost.items():ln(f"- 主实验 {k}: {v['episodes']:,} 个实际完整模拟回合、{v['steps']:,} 步；含实跑参照、教程及事后补全的问题表。")
 ln(f"- 主实验上游另计：{dict(up)}。解释专用实验另计 {h['paid']['episodes']:,} 回合/{h['paid']['steps']:,} 步，事实回执实验另计 {r['paid']['episodes']:,} 回合/{r['paid']['steps']:,} 步。物理相同的程序在同一扰动/状态内只实跑一次，各分支个人预算另列。")
 ln(f"- 程序可离线加载，无需训练器。完整导出对照从原始记录复现 {port['paired_factual_read']} 次事实读入、{port['whole_keeps_replayed']} 次确认后保留和 {port['post_confirmation_steps']:,} 个后续请求。从源码、模型到检查原件都保存在本目录；首次事实拟合小接线失败（全局先验向量未按配对行展开）及因缺少该输出而未起跑的接线命令保留。改正后才首次运行该正式队列；没有为追求好结果重跑盲测。")
 ln('- 两条历史轨相关；干预效用只在这个可复现前缀的热过程和有界候选空间中可验证。均方误差、改变选择、改变实际轨迹、改善未来结果分别报告。不把提高预测精度或出现一次正结果当成完成通用强化反馈学习。没有重跑或宣称胜过原追逐地图四／五组，也没有改变旧自动接续。')
 (P/'RESULTS.md').write_text('\n'.join(txt)+'\n',encoding='utf8')
 modes=['original_scalar','calibrated_scalar','matched_capacity_placebo','real_facts']
 with (P/'receipt_by_source.csv').open('x',encoding='utf-8-sig',newline='') as f:
  wr=csv.writer(f);wr.writerow(['source','n_failed',*['mse_'+n for n in modes],*['future_gain_'+n for n in modes],'real_minus_scalar_future','real_minus_placebo_future'])
  for i,z0 in r['bysource'].items():
   bz=z0['roles'];wr.writerow([i,z0['n'],*[bz[n]['mse'] for n in modes],*[bz[n]['gain'] for n in modes],bz['fact_vs_calibrated_scalar']['gain'][0],bz['fact_vs_matched_capacity_placebo']['gain'][0]])
 (P/'case_examples.json').write_text(json.dumps(slices,ensure_ascii=False,indent=2),encoding='utf8');print('saved RESULTS, source table, case examples')
if __name__=='__main__':main()

