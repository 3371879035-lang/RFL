"""Report all fixed comparisons; do not select a different model by task."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
NAMES={'v235_age':'V235旧时效强对照','v238_flat_joint':'V238原联合评分/平坦共享',
       'v239_flat_outcome':'V239结果评分/平坦共享','full_outcome':'仅完整条件消融',
       'joint_prior_outcome':'V241结果评分/联合先验','joint_prior_joint':'V241联合评分/联合先验'}
TASKS={'contextual':'情境区分','continuous':'连续条件','stochastic':'随机反馈','delayed':'两步延迟',
       'rule_reversal':'规则反转','goal_reversal':'目标反转','hidden_context':'不可见条件',
       'localized_reversal':'局部规则反转','stochastic_reversal':'随机规则反转','nuisance_shift':'无关坐标平移'}
WINDOWS={'first32':'前32回合（0—31）','middle32':'中间32回合（32—63）',
         'post_early32':'后半程初期32回合（64—95）','last32':'最后32回合（96—127）','all':'全128回合'}


def main():
    c=json.loads((HERE/'contract.json').read_text())
    r=json.loads((HERE/'run1/result.json').read_text()); s=r['summary']
    audit=json.loads((HERE/'run1/stored_review.json').read_text())
    diag=json.loads((HERE/'run1/diagnostic.json').read_text())
    model=json.loads((HERE/'run1/model.json').read_text())
    receipts={name:json.loads((HERE/f'{name}/exit.json').read_text()) for name in ('unit1','capture1','review1','diagnostic1')}
    link=lambda filename:f'[{filename}]({(HERE/filename).as_posix()})'
    text=['# V241：联合条件事实与跨条件经验先验',
          '', '2026-11-15。先完成数学推导与6项定向测试，再执行一次新的固定矩阵；参数没有训练。',
          '', '## 一、实际结论',
          '', '**本轮修复了平坦共享削弱联合条件的一部分缺陷，但没有全面超过旧时效强对照。**',
          '', '1. **机制隔离有明确结果。** 在相同结果评分、同一21候选预测/误差/检索方式下，只把最终混合限制为原完整条件3个候选，两步任务全程成功率从58.01%变为72.46%，前32回合从27.73%变为51.95%。8个配对种子中7个提高、1个下降。这个对照支持“平坦混入粗条件候选会损害联合情境决策”，不是单靠改评分就能解决。',
          '2. **新的联合条件+共享先验确有改善。** 固定使用结果评分，两步任务前32回合50.78%，全程69.43%；相对平坦结果评分提高23.05和11.43个百分点。但相对V238原联合评分，全程只高0.49个百分点，配对4正/1零/3负；相对旧时效强对照仍低3.125个百分点。不能挑最弱版本作为唯一对照。',
          '3. **并非简单禁用共享。** 无关坐标平移后的32回合，新方法87.50%，旧时效强对照82.81%，8种子6正/1零/1负；不过平坦结果评分90.23%更高。仅完整条件消融82.81%，没有这个复用优势。新方法是性能取舍的改善，不是所有场景占优。',
          '4. **规则真正改变仍是未解断点。** 反转后32回合新方法58.20%，旧强对照64.06%，配对1正/0零/7负。新的联合评分版本也只有58.59%。不能把这项负结果藏在平均值里。',
          '5. **保留两种评分结果，不按任务挑选拼装。** 新结果评分与新联合评分都完整执行；本文主分析始终使用joint_prior_outcome，没有在不同任务间切换到较好版本。',
          '', '## 二、改了什么，没改什么',
          '', '旧模型把完整条件经验、只看单个条件的经验和忽略条件的经验并列混合。新模型不增加候选数量，只改变每个候选内的经验合成：',
          '', '```text',
          'd_i = L_i G_i 1[a_i=a]                         # 完整条件的相似经历',
          'r_i = (1-L_i) S_i G_i 1[a_i=a]                 # 剩余跨条件信息',
          'p_i = d_i/(D+α) + α/(D+α) · r_i/(R+α)',
          'p_unknown = α/(D+α) · α/(R+α)',
          '```',
          '', 'L是完整观测的相似度，S是候选条件范围的相似度，G是时效；D、R分别是相应质量之和，α=.1沿用原设定。完整条件候选的r=0，仍精确保留原3个候选。',
          '', '共享经验作为连续加权的经验先验，不再与局部事实平起平坐；联合条件下的真实经历增多时，可逐步修正该先验。相似经历仍是参考，不是假定历史就是当前答案。每条事件合并为一个概率质量，不宣称增加了独立证据数。详细归一化与逐事件质量推导见 '+link('MATH.md')+'。',
          '', '没有新增行动禁令、批准更新门槛、额外回退规则或训练器。距离、时效、探索、动作温度、规划深度、目标与环境均不变；不把场景名称、反转时刻、正确动作或隐藏原因交给学习器。修改的是冻结神经算子之间的合成运算，权重张量内容与V238相同，不是梯度训练。',
          '', '**数学边界：** 原核相似度、α与时效集合仍是归纳偏置；归一化先验质量不是已经校准的置信概率。经验选择仍以实际预测误差更新，并未证明等价于最佳行动收益。',
          '', '## 三、实验与真实执行',
          '', f'- 原10任务 × 新8种子 × 6组 × 128回合：{r["actual_episodes"]:,}个实际任务回合、{r["actual_actions"]:,}次实际动作。种子：'+', '.join(map(str,c['seeds']))+'。',
          '- 每一组都经历真实选择→环境返回事实→写入自己的历史，不共享事后答案。同task/seed的环境外生随机量和动作抽样流配对；轨迹因行为不同可不同。',
          '- 4个独立task/seed并行；单个历史的事件先后顺序不并行。',
          f'- 新程序{model["parameters"]}个冻结参数，其中{model["nonzero_parameters"]}个非零；参数更新0，保存/重载一致，每个运行前后权重散列一致。',
          '- 6项新单元测试（56条手工构造事件）首次退出0；新native首次退出0；存储数值复核首次退出0；事后只读诊断退出0。没有修改或重跑V239/V240原结果。',
          f'- native程序内部耗时{r["elapsed_seconds"]:.2f}s，外层捕获耗时{receipts["capture1"]["wall_seconds"]:.2f}s；存储复核{receipts["review1"]["wall_seconds"]:.2f}s。这是此次运行记录，不是生产吞吐基准。',
          f'- NumPy按保存的事前历史重建{audit["actual_records_read"]:,}条记录的动作/计数/结果，其中{audit["joint_scores_checked"]:,}个联合评分、{audit["outcome_scores_checked"]:,}个结果评分，并核对候选分布、分配和经验表示。最大数值差{max(audit["max_numerical_differences"].values()):.3g}。',
          '- 复核不执行环境或学习器；使用保存的早先误差和表示。完整后继Q的公式由定向测试核对，不声称已对所有原始轨迹逐步独立重演完整Q。旧时效组重核动作/计数/结果/权重，未在本复核器内重推其全部预测。',
          '- 本轮有限工程实验的独立训练历史是8个种子；回合数/动作数不能冒称独立科学样本数。不是独立专家复现，也不是普遍归因能力、陌生迁移或超过训练RL的证明。',
          '', '## 四、全部结果',
          '', '数字为8个种子平均成功率（%）。不可见条件和随机反馈本就存在无法由当前可见信息完全消除的不确定性；不将其得分与确定任务混成“总体排名”。']
    for window,title in WINDOWS.items():
        text += ['', '### '+title, '', '|任务|'+'|'.join(NAMES[v] for v in c['variants'])+'|',
                 '|---|'+'|'.join(['---:']*len(c['variants']))+'|']
        for task in c['tasks']:
            text.append('|'+TASKS[task]+'|'+'|'.join(f'{100*s[task][v][window]:.2f}' for v in c['variants'])+'|')
    text += ['', '## 五、关键配对差值（百分点）', '', '每个单元格为均值差；括号为8种子的正/零/负数量。完整逐种子差值保存在 '+link('run1/stored_review.json')+'。', '',
             '|任务/窗口|修改组|对旧时效强对照|对V238原联合评分|对V239平坦结果评分|', '|---|---|---:|---:|---:|']
    for task,window in [('delayed','first32'),('delayed','all'),('nuisance_shift','post_early32'),('rule_reversal','post_early32')]:
        for method in c['variants'][3:]:
            values=[]
            for baseline in c['variants'][:3]:
                d=audit['comparisons'][task][method][baseline][window]
                values.append(f'{100*d["mean"]:+.2f} ({d["positive"]}/{d["zero"]}/{d["negative"]})')
            text.append('|'+TASKS[task]+'/'+WINDOWS[window]+'|'+NAMES[method]+'|'+'|'.join(values)+'|')
    text += ['', '## 六、实际选择链：不只看总分', '', '这是结果后对已执行轨迹的诊断，不是新的环境实验；正确动作只在此分析端读取环境机制，未送入网络。两步任务前32回合共8×32=256条实际轨迹。', '',
             '|组|第一步正确|第一步正确后第二步也正确|完整成功|', '|---|---:|---:|---:|']
    for variant in c['variants']:
        d=diag['delayed_actual_chain'][variant]['first32']
        text.append(f'|{NAMES[variant]}|{d["first_correct"]}/256 ({100*d["first_accuracy"]:.2f}%)|{d["success"]}/{d["first_correct"]} ({100*d["second_accuracy_given_first_correct"]:.2f}%)|{d["success"]}/256 ({100*d["success_rate"]:.2f}%)|')
    text += ['', '结果评分平坦共享的122次第一步正确、71次最终成功，变为新方法的163次第一步正确、130次最终成功。改善同时出现在首个选择和接续选择；不是仅靠把已经失败的后半程分数修饰成更好。各组条件成功率的分母来自各自实际轨迹，不能当作共同状态分布上的独立因果效应。',
          '', '## 七、剩余问题在哪里',
          '', '**已经解决的部分：** 当前联合条件事实与粗粒度历史不再直接平摊，多步决策的明显损失大幅收回，同时没有彻底放弃跨条件共享。',
          '', '**没有解决的部分：** 新方法对规则真正反转的适应仍慢于旧时效强对照，稳定的连续/随机条件也未普遍占优。完整条件的相似，不等于旧规律现在仍成立；而无关坐标改变，也不等于规律失效。空间条件的适用性与时间上的有效性仍需要被区分。',
          '', '**不能草率归因于“共享先验又把答案带错”。** 对反转后256个已记录查询，固定真实历史和实际时效分配，只读去掉当前查询的共享项：joint_prior_outcome的共享项使8个查询的贪心排名由错变对，仅1个由对变错，其余没有这个正确性变化。它在该固定历史下并非普遍有害；这个只读分解没有重新采集轨迹，不能据此反事实宣称移除它后的学习曲线。',
          '', '无关坐标平移后的同类分解，10个查询由错变对、0个由对变错；这支持当前共享项确实在部分查询中提供有用信息，而不只是结构名称变了。分解重建Q最大误差 '+f'{diag["max_q_component_error"]:.3g}'+'。',
          '', '**下一处应单独检验的技术问题：** 变化后的实际误差如何改变时效候选与历史误差的信用分配，以及此前行为如何改变后续可用经验。本轮没有把这两者分离，不能说已经找到唯一原因；也不应再同时修改评分、表示和规划，或添加手写“规则已反转”的检测答案。',
          '', '保留V235旧时效强对照和所有零/负结果。V241是一个有明确局部收益的候选，不替换成“已全面优于基线”的默认结论；没有启动训练、追逐地图适配、自动任务或Git推送。',
          '', '## 八、可复用产物', '',
          '- 数学模型：'+link('MATH.md'),
          '- 冻结网络/记忆实现：'+link('program.py'),
          '- 固定实验范围：'+link('contract.json'),
          '- 原始结果入口：'+link('run1/result.json'),
          '- 保存的1155参数模型：'+link('run1/initial_program.pt'),
          '- 完整数值复核：'+link('run1/stored_review.json'),
          '- 事后选择链/共享项诊断：'+link('run1/diagnostic.json'),
          '- 运行、复核与测试捕获分别在capture1、review1、unit1；run1内保存480组压缩逐事件轨迹。', '']
    with (HERE/'RESULTS.md').open('x',encoding='utf-8',newline='\n') as f: f.write('\n'.join(text))
    print('Wrote RESULTS.md; no new interaction or parameter update.')


if __name__=='__main__': main()
