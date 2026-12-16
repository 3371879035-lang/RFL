# V400｜强化反馈学习：从历史候选到自己的实际试验
入口：[研究结论](FINDINGS.md) · [分组数据与对照](RESULTS.md) · [每个训练来源的结果](by_source.csv) · [同任务训练剂量](dose.csv)。

本目录使用既有热过程仿真器，在新的任务实例上试验。研究单位是一个接收处/训练来源，不是一次环境步。本轮未修改旧研究，也不是把 V399 的总结重新跑一遍。

- **局内**：[建模](MODEL.md)、[网络](learner400.py)、[实际练习](practice400b.py)、[整套程序交互](plant400.py)、[训练与盲测](study400b.py)。八个来源的持续训练保存在 [run2](run2)，训练状态是每来源的 continuation.pt。[原始盲测重算](run2/readout/all.json) 与 [实际请求/真正执行分开读数](run2/reactions/result.json)。
- **局外**：[由实试历史发现条件规则](hypotheses400.py)、[发现/异期估值的训练数据索引](library1/sources.json)、[在新局面提问和确认](rehearse400.py)、[逐家族结果和真实模拟器轨迹的读数](family1/readout2/all.json)。调查和全方案确认用不同扰动，最后的未来评估不用来选方案。
- **反馈在物理上有没有被检验**：[检查约定](receipt_question.md)、[尝试记录和条件读取器](evidence400.py)、[留一来源、先锁选择再连接未来后果的结果](receipt1/result.json)。
- **要求模型据第一份答案决定下一项要检验的猜想**：[后续假设和对照](proposal_contract.json)、[可执行的调查策略](revise400.py)、[新局面里真的试完的结果](proposal1/readout/all.json)。与前两项的接收处、扰动和成本分开。
- **实测后纠正执行公式**：[数学定位、用原权重做的新对照](IDENTITY.md)、[无训练参数的执行头修正](grounded400.py)、[各来源结果](identity_by_source.csv)。
- **能部署的局内程序**：[纯 NumPy 接口](policy400.py) 及 [权重/逐步还原对照](run2/portable)。它不是从终局倒推出来的一张答案表。只依赖本轮定义的公开输入协议（不是给任意游戏即插即用）。例如，在当前目录：
```python
from policy400 import Trained
agent = Trained.load("run2/portable/0/U", "live")
ep = agent.begin(public_pre, default_request, goal_bit, legal_mask)
send(ep.first_request)      # 由调用者在真实/模拟环境执行
# 每到一个新的可行动时刻：只传此刻的公开观察、上一实际执行、首步实际执行、
# 上一请求及首步时的公开观察；不给终局。返回 -1 代表沿用本地默认动作。
if not ep.done:
    a = ep.next(clock, (current_public, previous_delivered, first_delivered,
                        previous_requested, initial_public))

```
有默认对照前缀的变体还要真正支付并传入对照前缀；这里的 live 变体无需它。返回 -1 既可能是继续等待也可能是整套程序已结束，后者见 ep.done。需要延续训练时用当前环境和保存的优化器/记忆，而不是改这些静态部署权重。
