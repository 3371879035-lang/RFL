"""Describe completed fixed experiments, without rerunning any environment."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
LABELS={'v235_age':'旧时效强对照','v238_joint':'原V238','v239_outcome':'统一反馈评分','v239_task':'统一任务投影','split_joint':'即时/原延续分开','split_live':'即时/有效延续分开'}
TASKS={'contextual':'条件选择','continuous':'连续条件','stochastic':'稳定随机','delayed':'两步延迟','rule_reversal':'整体变规则','goal_reversal':'变目标','hidden_context':'关键条件不可见','localized_reversal':'局部变规则','stochastic_reversal':'随机变规则','nuisance_shift':'干扰坐标平移'}
WINDOWS={'first32':'前32回合','middle32':'第32—63回合','post_early32':'第64—95回合','last32':'末32回合','all':'全程'}


def main():
    c=json.loads((HERE/'contract.json').read_text(encoding='utf-8'))
    result=json.loads((HERE/'run1/result.json').read_text(encoding='utf-8'))
    audit=json.loads((HERE/'run1/stored_review.json').read_text(encoding='utf-8'))
    model=json.loads((HERE/'run1/model.json').read_text(encoding='utf-8'))
    s=result['summary']; cmp=audit['comparisons']
    diagnosis=json.loads((HERE/'run1/delay_diagnostic.json').read_text(encoding='utf-8'))
    lines=['# V240：分项代数成立，但当前经验估计仍不足，不能替换强对照','',
      '2026-11-15。先保留V239的局部改善和显著退步，再推导Bellman分项、修改冻结程序，独立执行本轮新种子矩阵。没有修改旧实验，没有训练参数，没有按结果重跑。','',
      '**实际决定：不采用split作为通用默认。** 干扰平移的局部问题有改善，但两步任务明显退步；数学分解正确不代表各分项经验估计已经可靠。本轮没有把手写网络整体修好。',
      '干扰平移后32回合，去坐标评分88.28%对原V238/旧时效均80.08%，+8.203125点；V239另一批新种子中同方向+7.421875点（对V238）。这是两个有限矩阵的局部重复结果，不是跨任务通用性。',
      '两步任务全程旧时效63.77%、V238 58.20%、保留原延续评分的split 48.93%、有效延续评分split 46.09%。第一阶段平均选择更差；不能拿末窗追上部分差距来隐藏冷启动损失。','',
      '## 1. 为什么继续改','',
      'V239说明：去掉无关坐标评分可以改善干扰平移，但统一更换评分损害了两步任务。不能把历史整体判断为“有用/没用”：即时反馈与后继转移可能需要不同的适用性。',
      '利用Q=E[r]+gamma E[(1-d)V(next)]分别估计两项，不需要假设两者独立。新实现没有额外审批、回退策略或任务名路由。也没有V239的后继经验探针，不把脑内估计当作实际未来标签。',
      '共享同一组权重时，新程序已在定向测试中还原V238的Bellman输出；终止后延续项严格为0。','',
      '## 2. 必须看的同批对照','']
    for task,w in [('nuisance_shift','post_early32'),('delayed','first32'),('delayed','all'),('delayed','last32'),('rule_reversal','post_early32'),('stochastic_reversal','all')]:
        lines+=['### '+TASKS[task]+' / '+WINDOWS[w],'',
                '|方法|成功率|相对旧时效：百分点；种子正/平/负|相对V238：百分点；种子正/平/负|',
                '|---|---:|---|---|']
        for v in c['variants']:
            columns=[]
            for ref in ('v235_age','v238_joint'):
                if v in cmp[task]:
                    delta=cmp[task][v][ref][w]
                    columns.append(f'{delta["mean"]*100:+.4f}；{delta["positive"]}/{delta["zero"]}/{delta["negative"]}')
                else: columns.append('—')
            lines.append(f'|{LABELS[v]}|{s[task][v][w]*100:.2f}%|'+'|'.join(columns)+'|')
        lines.append('')
    lines+=['## 3. 已检查实际动作链，而非只解释总分','',
            '事后只读分解两步任务的前32回合：P(成功)=P(第一步正确)×P(第二步正确|第一步正确)。正确性仅由分析程序根据既有环境定义核对，不提供给模型。','',
            '|方法|第一步正确率|已走对第一步时，第二步正确率|成功率|','|---|---:|---:|---:|']
    for v in c['variants']:
        dr=diagnosis['result'][v]['first32']
        lines.append(f'|{LABELS[v]}|{dr["first_correct_rate"]*100:.2f}%|{dr["second_correct_given_first_correct"]*100:.2f}%|{dr["success_rate"]*100:.2f}%|')
    lines+=['',
      '拆分版既没有更快选对第一步，走对之后的第二步也更差。问题不能只归于训练回合少：同回合预算下，经验被转成正确决策的效率仍低；但这张分解表不单独证明唯一因果来源。',
      '另查了“虚构大量即时收益/回报循环膨胀”的解释：第一步真实即时反馈均为0，split_joint前32回合预测均值仅0.00678，低于V238的0.01063；全部1024次第一步查询没有Q超过真实上界0.95。第二步仅1次超过上界1。因此没有证据把本轮普遍退步归因于Q普遍爆炸，不能凭猜测加裁剪或门禁。',
      '仍需解决的是条件性经验如何可靠地决定动作，尤其是情境、阶段、先前选择的联合条件。当前候选只有完整坐标、空范围和单坐标；完整候选保留这些条件，其他候选会省略部分条件。它们的混合和预测评分是否过早稀释有用条件，是下一项待隔离验证的假说，不是这轮已证明的唯一根因。','',
      '## 4. 全部任务和窗口','',
            '每格为8个新种子的在线成功率均值，单位%。各组同任务、种子、动作随机数流，各128回合；回合不是独立统计N。以下不是独立终态策略评估，不按末窗或单项排名包装通用优胜。']
    for w,label in WINDOWS.items():
        lines+=['','### '+label,'','|任务|'+'|'.join(LABELS[v] for v in c['variants'])+'|','|---|'+'---:|'*len(c['variants'])]
        for t in c['tasks']:
            lines.append('|'+TASKS[t]+'|'+'|'.join(f'{s[t][v][w]*100:.2f}' for v in c['variants'])+'|')
    lines+=['','## 5. 实际成本','', '|任务|'+'|'.join(LABELS[v] for v in c['variants'])+'|','|---|'+'---:|'*len(c['variants'])]
    for t in c['tasks']:
        lines.append('|'+TASKS[t]+'|'+'|'.join(f'{s[t][v]["wall_seconds"]:.4f}' for v in c['variants'])+'|')
    lines+=['','上表为平均秒/128回合，含记录写入和4进程资源竞争，不是生产推理基准；V239控制还保存三类分数及后继探针。不能把该开销当成理论必需成本，也不能不报实际成本。','',
      '## 6. 验证与限制','',
      f'- 5个新定向测试首次0，另有24条人工构造事实，不计实际环境预算。首次矩阵0：{result["runs"]}运行、{result["actual_episodes"]}回合、{result["actual_actions"]}动作，内部{result["elapsed_seconds"]:.3f}秒。',
      f'- 独立NumPy存档复核首次0：{audit["actual_records_read"]}条记录；最大数值差{max(audit["max_numerical_differences"].values()):.3g}。即时和延续两套权重分别复核；完整后继Q复算在定向测试，不冒称全部轨迹独立重演。',
      '- 复核JSON沿用字段名task_and_outcome_scores_checked=45056；本轮其实际含义是22528条V239的任务/反馈评分，加22528条split的反馈/延续评分，不是45056条都使用任务探针。原回执字段保留，解释在此，不重跑复核。',
      f'- 9个单步任务中，两种split的实际行动序列相同：{audit["non_delayed_two_split_same_action_runs"]}/72。这与没有延续项的数学定义一致，不是任务名分流。',
      f'- {model["parameters"]}个冻结参数、{model["nonzero_parameters"]}非零；与V238相同权重内容，改变的是计算与记忆评分职责。SHA256 `{model["weights_sha256"]}`。各运行前后权重一致，参数训练0。',
      '- 没有比较训练后的RL；原时效控制也有真实反馈，不叫作“有反馈对无反馈”。两次实验合计122880回合/135168动作，但不同新版本的结论只在各自配对矩阵内比较。',
      '- 分开职责不保证经验表示正确、噪声下选择正确或探索覆盖充分；风险敏感目标不能直接套用本轮的期望分解。没有添加保护性门禁掩盖这些限制。','',
      '## 文件','',
      '- MATH.md、program.py：推导和冻结计算；contract.json：事前固定预算。',
      '- run1/result.json：全部均值及种子；run1/stored_review.json：全部成对差和算术核对。',
      '- run1/<task>_<seed>：真实逐动作压缩日志及单条运行汇总。',
      '- V239的正负结果见相邻consequence_score_v239/RESULTS.md，未删未改未重跑。']
    with (HERE/'RESULTS.md').open('x',encoding='utf-8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(HERE/'RESULTS.md'),new_environment_calls=0,parameter_updates=0)))


if __name__=='__main__': main()
