# V253 手写反馈网络：经验适用性的一个可执行修正

- [主要结果与全家族表](RESULTS.md)：四格模型实际做成更多两因素任务，但不能宣称正确诊断了原因。
- [实做再决定：验证结果与成本](DIRECT_RESULTS.md)：提出至多两种改法，让真实结果改变采用；同时保留会正常学习的强对照。
- [事前建模](MATH.md)、[核心代码](network.py)、[固定方案和预算](contract.json)、[当前局部选择](selection.json)。本版本有三个可运行的冻结网络检查点，位于 run1/。
- 上一步[按决策后果挑选试法的实验](../decision_relevant_probe_v252/RESULTS.md)，没有据此替换正常练习。

调用区分开两件事：权重不训练，观察到真正发生的行动和终局才更新外部事实记忆。四格接口只适用于这里的四个二元决策，并非任意观察空间的通用模型。

~~~python
from network import make, core
net, memory = make("independent_cells")
w, per_structure, mu = memory.prediction()
action = core.choose_max(mu, public_legal_plans, tie_uniform)
# 在真实环境执行 action；用实际完成的组合和返回的终局，不用模型预测：
memory.observe(executed_plan, observed_terminal_success)
~~~
