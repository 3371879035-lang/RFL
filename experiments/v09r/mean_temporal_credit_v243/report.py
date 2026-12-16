"""Retain both iterations, including the unsuccessful structural-only change."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
NAMES={'v235_age':'旧时效强对照','v241_outcome':'V241原方法','factor_energy':'仅拆分结构/能量时间评分','mean_profile':'V243均值时间评分'}
TASKS={'contextual':'情境区分','continuous':'连续条件','stochastic':'随机反馈','delayed':'两步延迟',
       'rule_reversal':'规则反转','goal_reversal':'目标反转','hidden_context':'不可见条件',
       'localized_reversal':'局部规则反转','stochastic_reversal':'随机规则反转','nuisance_shift':'无关坐标平移'}
WINDOWS={'first32':'前32回合（0—31）','middle32':'32—63回合','post_early32':'64—95回合','last32':'最后32回合（96—127）','all':'全128回合'}


def main():
    c=json.loads((HERE/'contract.json').read_text()); r=json.loads((HERE/'run1/result.json').read_text()); s=r['summary']
    audit=json.loads((HERE/'run1/stored_review.json').read_text())
    prior=json.loads((HERE/'identity_diagnostic.json').read_text())
    old=HERE.parent/'temporal_credit_v242'
    old_result=json.loads((old/'run1/result.json').read_text())
    receipts={name:json.loads((HERE/f'{name}/exit.json').read_text()) for name in ('unit1','capture1','review1')}
    link=lambda p,label=None:f'[{label or p.name}]({p.as_posix()})'
    text=['# V242→V243：时效评分目标错位的定位与有限修正','',
          '2026-11-15。本次按“先推理、再修改冻结手写网络、再真实对照”完成两轮。没有训练参数，没有为场景增加行动禁令、审批门槛或回退策略。','',
          '## 1. 先说明实际结论','',
          '**数学上找到了并修正了时间评价目标的一个错位；实际效果只在部分规则变化任务改善，多步任务反而下降。因此不能说整体问题已经解决，也不将V243替换为全面更优的默认网络。**','',
          '- 第一轮V242只拆开“时效选择”和“共享范围选择”，没有稳定收益；全局时间信用在局部反转上明显更差。完整负结果见 '+link(old/'RESULTS.md','V242结果')+'。',
          '- 第二轮V243只把时间信用改为实际反馈均值MSE，范围信用仍保留原分布评分。对同轮V241原方法，规则反转后32回合63.67%→65.23%，随机规则反转44.92%→48.44%；局部反转75.39%→75.39%。',
          '- 对严格结构对照factor_energy，随机反转后32回合42.97%→48.44%，配对4正/4零/0负；规则反转62.89%→65.23%，3正/5零/0负。不能据此推论所有环境都有用。',
          '- 两步任务全程相对V241从65.62%降到64.06%，0正/1零/7负；相对factor_energy从66.11%降到64.06%，8个种子全部下降。旧时效强对照72.95%，仍明显更强。',
          '- 无关坐标平移后32回合87.50%，仍高于旧强对照82.81%，但低于V241和factor_energy的88.28%。保留复用效果，不掩盖此次退步。',
          '- 此轮变规收益对V241集中在少数种子：规则反转2正/6零/0负，随机反转3正/3零/2负。不能称作已经稳健普遍改善。','',
          '## 2. 发现的不是一个简单“忘得太慢”问题','',
          '读取V241旧记录发现，旧方法在反转后第16—31回合已给tau=4约76.8%的时效质量；条件信用也没有普遍保留更多旧误差。所以没有直接写一条“更快遗忘”的规则。',
          '', '旧联合选择的时效边际满足：', '', '```text',
          'pi_old[t] ∝ exp(-eta*L_full[t]) * Z_t',
          'Z_t = sum_scope prior_scope * exp[-eta*(L_scope,t-L_full,t)]',
          '```', '',
          '共享范围的相对优势会额外改变时效权重。但V242实验表明，去掉这种归一化耦合不等于性能更好；不能把它事后称为唯一bug。全局替代条件信用更差，说明不同情境下的变化不能简单混为一个时间分数。','',
          '## 3. 更具体的目标错位与数学修正','',
          '在现有二元、单步、终止反馈子域中，已知结果原子为[f/sqrt(2),1]，未知原子是全零。设未知概率质量为u，能量评分ES与反馈均值误差有精确关系：','',
          '```text',
          'ES = MSE_feedback + (sqrt(3/2) - 1/2) * u^2',
          '```','',
          f'这个等式在三类变化任务的{prior["records"]}条真实已存预测上最大误差{prior["max_identity_error"]:.3g}。短时效有更少有效事实，u通常较大；额外项可能改变时效排序。局部反转后的完整条件候选，tau=4/32/128的平均反馈MSE为[.09481,.13436,.16206]，原评分为[.17537,.14938,.17019]：近期与中期的排序翻转。',
          '', '这里的额外项是候选预测的内部损失，不是环境给失败另扣奖励；能量评分本身也不是错误，它评价的是更完整的分布/终止预测。问题是把该目标直接用来决定对控制有用的记忆时效。',
          '', 'V243保留候选经验分布和范围评分，只让时间信用读取执行前均值预测与执行后真实事实之间的MSE：','',
          '```text',
          'e_mean[j,t] = ||predicted_feedback_before_action[j,t] - actual_feedback[j]||^2 / F',
          'T_t(x,a) = sum_j W_j(x,a) * e_mean[j,t]',
          'time_weight = softmax(-eta*T)',
          'joint_weight[scope,t] = time_weight[t] * conditional_scope_weight[scope|t]',
          '```','',
          '对线性目标g，(gᵀ(m-f))² ≤ ||g||² F·MSE，所以该目标约束一步目标预测误差；不保证长期回报。不是用手写正确答案替代学习，也不是扣掉一个二元专用惩罚。新误差直接从真实向量反馈计算。完整推导见 '+link(HERE/'MATH.md')+'。','',
          '## 4. 原样保留的执行条件','',
          '- V243使用新种子：'+', '.join(map(str,c['seeds']))+'。旧强对照、V241、V242实现均不改，只在这组新实例中作为同时配对对照。不能把两轮不同种子的绝对分数直接相减归因于模型。',
          f'- V243：{r["actual_episodes"]:,}实际回合、{r["actual_actions"]:,}实际动作，320条独立task/seed/方法运行；原10任务、8种子、4组、各128回合。每个方法保存自己的真实经历。',
          f'- 加上V242本次合计{r["actual_episodes"]+old_result["actual_episodes"]:,}回合、{r["actual_actions"]+old_result["actual_actions"]:,}动作；两轮分别有事前合同/预算与唯一capture。V241及更旧的原运行没有被重新执行或覆盖。',
          '- 每轮6项新定向测试均首次退出0，每轮42条手工事件；两轮合计84条单元事件，不混为主实验回合。',
          '- 1155个冻结参数（140非零），全部运行前后权重不变，参数更新0。mean_errors是实际经历的评分状态，不是参数训练。',
          '- 当前观察和事实、先预测后评分、全部动作、探索.15、温度.15、gamma=.95、规划深度4、核距离、候选时效、历史容量都不改。没有任务名、反转时刻、正确动作进入网络。',
          f'- V243 native首次退出{receipts["capture1"]["exit_code"]}，内部耗时{r["elapsed_seconds"]:.2f}s，外层{receipts["capture1"]["wall_seconds"]:.2f}s；只读复核首次退出{receipts["review1"]["exit_code"]}。不是生产吞吐基准。',
          f'- NumPy读取全部{audit["actual_records_read"]:,}条新记录，重建候选分布、条件分配、时效分配、实际事前评分和回合结果；最大数值差{max(audit["max_numerical_differences"].values()):.3g}。使用存储的先前误差/表示；完整后继Q由定向测试核对，不声称全轨迹都独立重跑完整Q。',
          '- 这些是小任务、8个独立种子的局部工程证据，动作数不是独立科学N；没有正式总体检验、训练RL胜出证明、陌生迁移或完整因果归因证明。','',
          '## 5. V243全部结果（成功率%）','']
    for window,title in WINDOWS.items():
        text+=['### '+title,'','|任务|'+'|'.join(NAMES[v] for v in c['variants'])+'|','|---|---:|---:|---:|---:|']
        for task in c['tasks']:
            text.append('|'+TASKS[task]+'|'+'|'.join(f'{100*s[task][v][window]:.2f}' for v in c['variants'])+'|')
        text+=['']
    text+=['## 6. 新方法的配对差值','', '单位百分点，括号为8种子的正/零/负数量；本表不把重复窗口当独立检验。','',
           '|任务/窗口|对旧强对照|对V241|对同结构能量时间评分|','|---|---:|---:|---:|']
    for task,window in [('rule_reversal','post_early32'),('localized_reversal','post_early32'),('stochastic_reversal','post_early32'),('delayed','first32'),('delayed','all'),('nuisance_shift','post_early32')]:
        values=[]
        for base in c['variants'][:3]:
            d=audit['comparisons'][task]['mean_profile'][base][window]
            values.append(f'{100*d["mean"]:+.2f} ({d["positive"]}/{d["zero"]}/{d["negative"]})')
        text.append('|'+TASKS[task]+'/'+WINDOWS[window]+'|'+'|'.join(values)+'|')
    text+=['','## 7. 真实时效分配有没有改变','', '下表是64—95回合真实所选动作的平均tau=4权重，不是另一次策略评估。','',
           '|任务|'+'|'.join(NAMES[v] for v in c['variants'])+'|','|---|---:|---:|---:|---:|']
    for task in ('rule_reversal','localized_reversal','stochastic_reversal','delayed'):
        values=[]
        for variant in c['variants']:
            alloc=[]
            for seed in c['seeds']:
                stored=json.loads((HERE/f'run1/{task}_{seed}/{variant}.json').read_text())
                alloc.append(np.array(stored['allocation']['post_early32']).reshape(7,3).sum(0))
            values.append(f'{100*np.mean(alloc,axis=0)[0]:.2f}%')
        text.append('|'+TASKS[task]+'|'+'|'.join(values)+'|')
    text+=['', '改用均值误差确实使时间信用发生变化，而不是只换了报告字段。但两步任务也更多使用短时效，并伴随成绩下降；这些共变不独立证明唯一原因。','',
          '## 8. 下一关键问题与当前决策','',
          '**当前决策：保留V243为目标明确的实验候选，不把它替换成整体更强的主网络。** 当前规则反转有改善证据，但多步全程相对同结构对照8/8下降，不能用挑场景掩盖。旧强对照和两轮全部负结果保留。','',
          '下一关键问题已收窄为：时效/经验的评价仍主要看一步事实预测，而不直接看完整行动后果。两步任务中，第一步所有动作的即时事实都是[0,0]，该步均值误差本身无法直接区分不同首步选择对最后成败的影响；后续事实虽会进入记忆与规划，但并没有作为完整轨迹信用直接回到该次时间评价。',
          '', '这指出一个真实信息边界，不证明它是当前多步退步的唯一原因。下一修改需要数学上对齐实际完整轨迹的验证与候选经验的信用，避免拿最优续行动预测去评分实际探索行为，也不能读取评估器的正确原因。不是再加固定阈值、硬检测变规、增加参数或重复延长本轮。','',
          '同时，未知仍由现有零原子表征；本轮只修正时间信用使用的评价目标，没有宣称已解决一般不确定性表示。','',
          '## 9. 交付文件','',
          '- '+link(HERE/'MATH.md','数学推导'),
          '- '+link(HERE/'program.py','冻结网络与事实评分记忆'),
          '- '+link(HERE/'contract.json','固定实验合同'),
          '- '+link(HERE/'run1/result.json','本轮完整结果'),
          '- '+link(HERE/'run1/stored_review.json','全部存储数值复核'),
          '- '+link(HERE/'run1/initial_program.pt','保存的冻结参数'),
          '- '+link(HERE/'identity_diagnostic.json','评分恒等式的真实记录诊断'),
          '- '+link(old/'RESULTS.md','前一轮未奏效方案与全部负结果'),
          '', '没有启用训练、自动任务、云资源或Git推送。','']
    with (HERE/'RESULTS.md').open('x',encoding='utf-8',newline='\n') as f: f.write('\n'.join(text))
    print('Saved RESULTS.md with both positive and negative comparisons.')


if __name__=='__main__': main()
