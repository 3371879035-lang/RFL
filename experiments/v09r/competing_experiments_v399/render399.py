from prepare399 import P,j
def main():
 o=j(P/'findings.json');cov=j(P/'coverage1/stored_read.json')['counts'];v=j(P/'sequence2/identification.json')['metrics'];e=o['native'];L=[]
 def h(x):L.extend([x,''])
 def tab(head,r):
  L.append('| '+' | '.join(head)+' |');L.append('|'+'|'.join(['---']*len(head))+'|')
  for x in r:L.append('| '+' | '.join(map(str,x))+' |')
  L.append('')
 h('# V399：反馈调查与真实干预的结果');h(f"8 个既有训练来源并行练习 {e['online_seconds']/60:.2f} 分钟、{e['waves']} 波、{e['training_tickets']:,} 个配对，再整套试用和盲测。每来源每条历史用以往真实练习初始化 {e['warm_updates_each']} 次梯度更新，继续 {e['added_gradient_steps_each']} 次。U/T 为两条相关历史，不能把路径数当独立重复。")
 h('净效用是同局面两种行为真实后果的差，不是成功率。相对于既有参考，损失已达目标记 −1，保住它且新增当前目标记 +1，其余为 0；两次操作之差可能是 −2 到 +2。Brier 是五种可能变化的概率预测与实际分类的平方误差和，越低越好。')
 for k in ['U','T']:
  d=o['same_place'][k];t=o['new_place'][k];i=d['inquiry'];h('## '+k+'：原处未试动作及新局面');h(f"配对 {i['n']}，其中因实际源处未达目标发起 {i['investigated_failure']}；两种相反预言 {i['named_competitors']}，实际问答仅符合一个 {i['eliminates_one']}，两个都不符合 {i['unexplained_by_pair']}；主动和随机查不同动作 {i['different_question']} 次。预留动作真正优于默认 {i['positive_repair']} 次。新局面四种请求中有更好者 {i['physical_target_opportunity']} 次。")
  tab(['原处用什么答案','N','净效用','获益 / 受损','预留动作 Brier'],[(m,y['n'],y['net'],f"{y['help']} / {y['harm']}",f"{y['mean_brier']:.5f}") for m,y in d['arms'].items()])
  tab(['新局面行动方案','N','净效用','获益 / 受损'],[(m,y['n'],y['net'],f"{y['help']} / {y['harm']}") for m,y in t['arms'].items()])
  rows=[]
  for tag,z in o['training_dose'][k].items():
   a,n,rd,vi=[z[m] for m in ['active','none','random','vs_initial']];rows.append((tag,a['n'],f"{a['loss']/a['n']:.5f}",f"{n['loss']/n['n']:.5f}",f"{rd['loss']/rd['n']:.5f}",a['utility'],n['utility'],'—' if vi is None else vi['question_changed']))
  h('### 同一批原处、固定同一个未试动作的训练剂量比较');tab(['快照','N','主动问 Brier','不问 Brier','随机问 Brier','主动问净效用','不问净效用','对初版改问几次'],rows)
  b=o['timing'][k];h('### 后续分歧的双向实试');tab(['选择时间','实试数','差路正向修复净效用','好路反向损失的净效用','双方互换终局 / 原终局不同'],[(s,q['n'],q['forward'],q['reverse'],f"{q['both_exchange']} / {q['distinct']}") for s,q in b['cross'].items() if not s.startswith('delayed_')])
  tab(['新局面完整做法','对固定较早请求的净效用','对本地自然做法的净效用','获益 / 受损（对固定较早请求）'],[(s,q['net'],q['natural_net'],f"{q['help']} / {q['harm']}") for s,q in b['arms'].items()])
  f=v[k+'/transferred/all'];c=cov[k];w=v[k+'/delivered/2'];h(f"原处修复获益 {f['n']} 次，在相配新局面真试后 {f['positive']} 次改善、{f['negative']} 次变差、{f['unchanged']} 次不变。有 {w['n']} 对两路终局不同且交换的实际动作双向都送达；终局双方互换 {w['both_swapped']} 对、保持原样 {w['both_stayed']} 对。")
  h(f"事后诊断（不算学习成绩）：旧菜单实际能改善 {c['old_paid_positive']}/{c['n']}。固定学习器所选时点补全全部请求，能改善 {c['nominated_time_positive']}/{c['n']}。允许在任意可达后段时点（6–13）试单条请求，能改善 {c['any_later_positive']}/{c['n']}；有 {c['other_time_only']} 处所选时点没有改善选项、其他时点有。至少一条后段请求会造成损害的局面 {c['any_later_harm']} 个。这里的比较固定同一早期动作，不外推至多步策略。")
 h('## 实际成本与证据范围')
 for ph,c in e['native_by_phase'].items():h(f"A {ph}：{c['episodes']:,} 条完整操作/参照路径，{c['steps']:,} 步；另有 {c['physical_preview_steps']:,} 前缀步。主动单问 U/T 各 {c['U/active/probes']:,}/{c['T/active/probes']:,} 次，分别花 {c['U/active/probe_steps']:,}/{c['T/active/probe_steps']:,} 步。控制组如用同条物理路径，则物理总量只计一次。")
 b=e['B_cost'];h(f"B 与 A 并行运行 {e['B_seconds']/60:.2f} 分钟，{b['episodes']:,} 条操作/参照路径，{b['steps']:,} 步；另有 {b['prefix_steps']:,} 条件决策前缀步和 {b['physical_preview_steps']:,} 上游预览步。C 另实做 {sum(c['new_paths'] for c in cov.values()):,} 条未试过的后段请求，{sum(c['new_steps'] for c in cov.values()):,} 步。")
 h('B 首次接线在记录首个终局时引用了未导出的轨迹编码函数，失败目录 sequence_wire1 原样保留。改为原执行器所用的公开轨迹编码器后，在新根先接线再正式实测。C 是看过 B 后针对候选覆盖的诊断。共同任务上的训练剂量读数使用已真正执行的分支，不另算新模型实战或独立重复。')
 h('模型从过往实试学习检索、选择问题、修订预测及干预时点；但动作集合、单步干预、可观察差异这些假说形式仍由研究者限定。实试可以淘汰不合事实的解释，不等于发现唯一原因，也不等于已胜过纯 RL。')
 with (P/'RESULTS.md').open('x',encoding='utf8') as f:f.write('\n'.join(L)+'\n')
if __name__=='__main__':main()
