from source422 import P22,read,sha,np
from collections import Counter
def main():
 o=P22/'exam1';zz=read(o/'result.json')['result'];p=read(o/'process_check.json')['result'];dv=read(o/'decision_check.json')['result'];t=read(P22/'fit1'/'exit.json');arc=read(P22/'bank'/'done.json');run=read(P22/'practice1'/'exit.json');pa=read(P22/'practice1'/'audit.json');ee=read(o/'exit.json');exam=read(o/'audit.json');pk=read(o/'portable.json');L=[];line=L.append;fmt=lambda x:format(x,'+.6f')
 def aggregate(work,key):return sum((Counter(j[key]) for j in work['workers']),Counter())
 pc,bc=aggregate(pa,'physical'),aggregate(exam,'physical');pn,bn=aggregate(pa,'counts'),aggregate(exam,'counts')
 line('# V422：一次意外提出猜想，另一次实践验证｜数值记录');line('')
 line('## 数据和成本');line(f"- 旧练习库 {arc['roots']:,} 条案例记录、{arc['distinct_numeric_ids']:,} 个不同数字编号，{arc['literals']} 个来自历史的数值分界。新练习八个来源的实际窗口数：{[x['windows'] for x in run['workers']]}；实际墙钟 {run['wall']/60:.2f} 分钟（每来源最多64窗或30分钟后完成当前窗）。新练习读到 {pn['ordinary']:,} 个普通开局、实展 {pn['study']:,} 条案例；为取得配对实验和未来目标实际运行 {pc['episodes']:,} 局、{pc['steps']:,} 环境步（包括参照运行）。")
 line(f"- 拟合 {t['train_cases']:,} 条训练案例、{t['validation_cases']:,} 条按窗留出的获票验证案例；每案3次重开并非3个独立训练案例。门控拟合 {t['fit_seconds']/60:.2f} 分钟；更长的是实际环境交互和生成训练证据。各模型选择的轮次/更新次数："+'，'.join(f"{k} {v['best']['epoch']}/{v['updates']}" for k,v in t['models'].items())+'。')
 line(f"- 新盲测8来源 × 每来源24窗口 × 两路径，{bn['ordinary']:,} 普通开局，{bn['failed']:,} 个失败，{bn['eligible']:,} 个可调查。真正取得后续验证的原未决/原有支持分别 {bn['funded0']:,}/{bn['funded1']:,}。测量两问法，另样本评估未来，合计 {bc['episodes']:,} 个物理回合、{bc['steps']:,} 步；盲测生成用时 {ee['wall']/60:.2f} 分钟。这不是同一模型实际花了全部分支的预算；每个比较方法只读自己付费选的一项。")
 line('- 主指标是最终留用行动相对原行动在另外32次环境扰动上的平均终局效用差。下表再减去“在第一次意外反馈后不再追加验证”的同案成绩。它不是胜率、百分比、整体地图分数或单次验证当场的回报。数值正负均保留。来源间共享实验设计，不把测量回合数当独立科学样本。')
 names=[('new','新条件＋实测后更新'),('sameq_mask_condition','同问、同符号，不看条件'),('sameq_null_retrained','同问，只读符号（独立拟合）'),('null','自己选问，只读符号（独立拟合）'),('sameq_frozen_confidence','同问、看条件，冻结可信度'),('sameq_no_receipt','同问、遮住整个验证回执'),('sameq_placebo','同问，按出现率匹配的替代条件'),('placebo','替代条件自行选问'),('always_other','总试与第一次追加问题不同的方案'),('always_other_initial','总试与最早共同试验不同的方案'),('always_repeat','总重试第一次追加问题的方案'),('uniform_empirical','均匀补练＋本案实测均值'),('newq_empirical','同问＋本案实测均值')]
 for mode,title in [('open','原未决案例'),('supported','原已有支持案例')]:
  a=zz[mode];line('');line(f"## {title}（{a['n']:,}）")
  if not a['n']:continue
  line('');line('| 方法 | 相对不再试的效用/案 | 验证步总数 | 新−此法/案 | 最终行动不同 | 新更好/更差 |');line('|---|---:|---:|---:|---:|---:|')
  for k,label in names:
   aa=a['arms'][k];c=a['comparisons'].get('new--'+k);line(f"| {label} | {fmt(aa['primary_vs_V421_stop']['mean'])} | {aa['steps']:,} | "+(f"{fmt(c['mean'])} | {c['changed']} | {c['better']}/{c['worse']} |" if c else '— | — | — |'))
  line('');line('除“不再试”的参照外，以上各法有同一张额外票；未问分支只供配对评估，不给其推断看。真实步耗另列（同问遮条件的步数完全相同）。')
  line('');line('| 预先划分 | 案例 | 提出条件 / 两项合取 | 实现预测条件 | 条件预测增益 / 匹配替代（nats） | Brier改善 | 只因看条件换行动 | 未来效用差/案 |');line('|---|---:|---:|---:|---:|---:|---:|---:|')
  for k,label in [('all','全部'),('both_surprised','两旧解释各自给实际符号≤5%'),('not_both_surprised','非共同意外'),('no_own','前面没有亲试过该项'),('has_own','已有该项亲试')]:
   g=a['groups'][k]
   if not g['n']:line(f'| {label} | 0 | — | — | — | — | — | — |');continue
   c=g['incremental_condition'];line(f"| {label} | {g['n']} | {g['nonempty']}/{g['conjunction']} | {g['verify_matched']} | {fmt(g['log_gain_nats'])} / {fmt(g['placebo_loggain'])} | {fmt(g['brier_gain'])} | {c['changed']} | {fmt(c['mean'])} |")
  d=a['comparisons']['new--sameq_mask_condition'];u=a['comparisons']['new--null'];g=a['groups']['all'];line('')
  line(f"- 对同问遮条件，独立未来前/后16次的效用差：{[round(x,6) for x in d['halves']]}；把验证扰动从第1个换成第2~4个（分别重开）的效用差：{[round(x,6) for x in d['four']]}。相对自行选问、独立拟合的符号组，四个扰动分别 {list(map(lambda x:round(x,6),u['four']))}。")
  line(f"- 原未分箱可信度平均 {g['preweight']:.5f} → {g['postweight']:.5f}，个案平均绝对移动 {g['mean_abs_move']:.5f}；有 {g['up']}/{g['down']} 条分别上调/下调；{g['distinct_syntax']} 种语法（含可能的空条件）。可信度不是原因占比。")
  c=p[mode]['all'];h=c['primary'];line(f"- 在同一验证中，先得知粗过程类别C给对终局符号的预测带来 {fmt(h['log_C'])} nats/案；在同一C内再观察所提条件B，额外 {fmt(h['log_B_beyond_C'])}，用替代条件额外 {fmt(h['log_placebo_beyond_C'])}。该分解是只读诊断，并非新行动组。")
  hx=c['same_root_both_conditions'];line(f"- 同案4次重开实际出现B两种状态的 {hx['n']} 案，事前所预测的终局差方向和本案观察方向，一致/相反/无可判方向 {hx['correct']}/{hx['wrong']}/{hx['tie']}；这是按实际出现两种状态的条件子集。")
  dx=dv[mode]['all'];line(f"- 真正关心的长期量：同问同验证符号时，见到B令对已试整套方案未来效用的预测平均绝对移动 {dx['mean_absolute_update_verified']:.6f}，未来32次均值对应的预测均方误差改善 {fmt(dx['selected_future_mse_gain'])}（正为更准）。同案32次事后可选行动最优与实际遮条件决定有差的 {dx['any_observable_headroom_within_menu']} 案，不是模型可预知的上限。")
  line('- 让自选符号组与新法消耗相同总验证步数的顺序前缀核算：新−符号组 '+fmt(a['common_step_caps']['null']['gain'])+' /案。')
 line('');line('## 可复现入口');line('- [模型与推导](MODEL.md) · [先定协议](PROTOCOL.md) · [盲测逐项汇总](exam1/result.json) · [过程条件分解](exam1/process_check.json) · [未来预测分解](exam1/decision_check.json) · [旧难例](historical/named.json) · [原始记录核查](exam1/audit.json)。')
 line(f"- [可运行小模型](feedback422.zip)，解压后使用 Python + NumPy 执行 `python -B replay422.py`。{len(pk['replay'])} 条实际公开回执已在独立临时目录复演；SHA-256 `{pk['sha']}`。复演不是重新运行环境。")
 (P22/'RESULTS.md').write_text('\n'.join(L)+'\n',encoding='utf8')
if __name__=='__main__':main()
