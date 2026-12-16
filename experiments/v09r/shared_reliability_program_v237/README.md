# V237：共享历史误差，同时按当前条件分配参考

2026-11-15。数学推导、固定权重网络和一次新种子的真实交互矩阵已完成。
参数训练为0；事实记忆和预测误差记忆正常更新。

## 改了什么

旧局部估计在相关历史很少时，会被一个“零误差先验”冲淡，抹平候选参考已有的差别。本版把每条实际误差记录的时效权重G分成相关部分H与共享余量R=G-H，计算b=H+[1/(1+sum R)]R，再统一归一化为真实记录权重W。

局部证据足够时，它自然占更大比例；局部证据不足时，其他历史提供已有的候选表现差异。每个事件仍只是一条实际记录，不把两个权重部分当两份独立证据。没有最低样本数门槛、审批、动作禁用、回退策略或额外处罚。

联合转移评分、21个参考、时效候选、规划深度与探索概率不变。只新增一个明确写定并冻结的共享强度lambda=1，不新增随机网络头。

## 实际结果

同一批8个新种子的两步任务：

|配置|前32回合成功率|全部128回合|末32回合|
|---|---:|---:|---:|
|旧局部V236|23.44%|52.34%|65.62%|
|仅移除零误差先验|26.95%|58.79%|75.00%|
|固定一半共享、一半局部|29.69%|61.23%|79.30%|
|本版按证据分配共享|37.50%|64.65%|77.73%|
|旧全局V236|30.47%|63.87%|77.34%|
|旧时效强对照V235|45.70%|70.12%|82.03%|

本版相对旧局部版，全程和末窗8个种子均改善；相对仅归一化消融，全程也8个均改善。改进不只是恢复误差尺度。相对固定半混合，全程更好，但末窗略低。

规则变化后，本版比纯全局更快适应，但仍有共享偏差：局部变规则的早期成功率71.09%，旧局部74.61%；随机变规则44.14%，旧局部45.31%。旧强对照在稳定延迟任务仍更好。全部结果见RESULTS.md。

## 加载

```python
from pathlib import Path
import sys

root = Path(r'D:\强化反馈学习\RFL-CausalChase-v0.3-dense-20261009\experiments\v09r\shared_reliability_program_v237')
sys.path.insert(0, str(root))
from program import load_model, ConditionalMemory

net = load_model(root / 'run1/initial_program.pt')
memory = ConditionalMemory(net)
observation, goal = [0., 0., 0., 0., 0.], [1., 0.]
prediction = net(observation, goal, memory)  # shared_local
# 按prediction['probabilities']真正执行动作，取得真实结果后：
# memory.observe(event_id, observation, actual_action, actual_feedback,
#                actual_next_observation, actual_terminal, prediction)
```

网络714参数、100非零，全部明确赋值并冻结。支持shared_local、fixed_half、local_normalized；后两种是消融，不是根据任务答案自动选择的策略。

## 文件

- MATH.md：事前推导及证据不重复计算的定义。
- program.py / run1/initial_program.pt：实际网络和可加载权重。
- RESULTS.md / run1/result.json：全部六组、九任务、八种子结果。
- run1/stored_review.json：真实记录、完整评分和共享公式的独立numpy重建。
- run1/weight_geometry.json：同一历史下的权重集中度比较，不是独立样本量或置信区间。

这是手写网络的基础数值任务研究，不是追逐地图训练、训练好RL的对比或通用归因能力证明。共享可以缓解局部证据稀疏，但不能消除跨条件偏差；相似度、时效尺度和共享强度仍是固定设计。没有参数优化、旧证据修改、Git推送或自动任务。
