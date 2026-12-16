# V236：完整转移评分与条件化经验可靠性

2026-11-14。数学推导、手写网络、实际交互对照与原始记录复核均已完成。
神经参数更新为 0；实际事实记忆与预测误差记忆正常更新。

## 已改的三处机制

1. 不再只评价眼前反馈均值。使用 energy score 评价“实际反馈、后继观测、终止属性”的联合经验分布；评价发生在真实结果到来之后，预测来自此前记忆。
2. 实现按当前条件和候选动作检索误差经验，并为每个被推演的后继状态重新计算可靠性，不沿用一个全局分数。
3. 按实际查询识别等价条件范围，分摊重复描述的先验；重复表达不能凭数量获得额外分配。

没有增加审批、拒绝行动阈值、回退策略、额外处罚或黑名单。21 个参考模型与旧 V235 相同，不通过扩大候选集合取得效果。

## 实际判断

**完整转移评分有实测价值，直接局部化可靠性仍未做好。不能宣布新组合全面优于旧网络。**

- 两步任务，同样局部化时，完整评分末窗 67.58%，即时评分消融 52.73%。
- 完整评分的全局版末窗 76.56%，旧 V235 组合 66.80%；八个新种子均改善。
- 但旧 V235 只调时效的强对照仍为 79.69%；局部版两步任务明显弱于全局版。
- 局部版在变化早期更适应：带随机性的规则改变后前 32 回合为 48.83%，旧组合 40.23%，旧时效对照 42.19%。
- 不按任务名自动切换到各行最高分版本，不拼成一个不存在的全胜算法。

默认 `joint_local` 是本轮明确受测的组合候选，不是推荐无条件替换旧时效版本。
`joint_global` 是同轮事前列出的消融/可运行配置，不是结果后重训的网络。

## 加载和真实反馈入口

```python
from pathlib import Path
import sys

root = Path(r'D:\强化反馈学习\RFL-CausalChase-v0.3-dense-20261009\experiments\v09r\conditional_transition_program_v236')
sys.path.insert(0, str(root))
from program import load_model, ConditionalMemory

net = load_model(root / 'run1/initial_program.pt')
memory = ConditionalMemory(net)
observation, goal = [0., 0., 0., 0., 0.], [1., 0.]
prediction = net(observation, goal, memory, mode='joint_local')
# 按 prediction['probabilities'] 执行一个实际动作，获得真实结果之后：
# memory.observe(event_id, observation, actual_action, actual_feedback,
#                actual_next_observation, actual_terminal, prediction)
```

713 个明确赋值并冻结的参数，99 个非零。保存与重载相同。
不使用预训练权重、不执行参数优化；这不是与训练好 RL 的比较，也不是追逐地图得分实验。

## 文件

- `MATH.md`：事前数学推导与公式边界。
- `program.py` / `run1/initial_program.pt`：网络、事实记忆、误差记忆和实际权重。
- `RESULTS.md`：完整六组结果、冷启动、变化早期、负结果与成本。
- `run1/result.json` / `run1/stored_review.json`：实测汇总与独立数值重建。
- `run1/<task_seed>/*.jsonl.gz`：实际行动、事实、先验预测和误差计算记录。
- `unit1`：首次 5 项通过、1 项合成测试夹具的 inference tensor 写入错误，原样保留。
- `unit2`：仅将出错夹具放进正确 inference_mode 后完成该项；未修改网络或重跑任务矩阵。

下一具体缺口是局部可靠性在稀疏证据下的估计：不能把少量、快速衰减的相关误差直接视为充分可靠，也不能凭“局部”这个名称认定比共享经验更好。这里需要改数学估计，而不是添加禁止行动机制。
