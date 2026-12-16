# V235：用真实误差调整经验时效与适用范围

2026-11-14。已完成数学推导、手写权重网络和一轮新实例实验，**参数训练 0**。

结果是部分成功：**经验时效适应获得了明确的局部改善；条件适用性组合还没有改好。** 本轮建议使用 `age_only`，不把默认的全组合实验候选当成更优替代。

## 改了什么

V234 固定使用所有坐标和 32 个事件的记忆时效。V235 写入了一个有限的参考模型集合：全坐标、不看坐标、分别看单坐标；与 4/32/128 个事件三种时效组合。每次真实行动前，各模型预测实际结果；实际结果到来后，更新其预测误差状态，再改变参考分配。

参数矩阵明确赋值，**656 参数、96 个非零**，全部冻结。变化的是记忆及误差状态，类似注意力系数随输入变化，不是优化器更新参数。没有随机审批头、置信度禁行、额外惩罚或失败动作黑名单。

采用“先混合条件转移模型，再用同一个混合模型推演”，不把各模型已经最大化的策略简单平均。未知先验、探索概率、目标读出和四步传播维持 V234 的定义。

## 当前可用配置

```python
import sys
from pathlib import Path
import torch

root = Path(r"D:\强化反馈学习\RFL-CausalChase-v0.3-dense-20261009\experiments\v09r\adaptive_weight_program_v235")
sys.path.insert(0, str(root))
from adaptive import load_model, AdaptiveMemory

net = load_model(root / "run1/initial_program.pt")
memory = AdaptiveMemory(net)
observation = [0., 0., 0., 0., 0.]
goal = [1., 0.]
prediction = net(observation, goal, memory, mode="age_only")
action = int(torch.multinomial(prediction["probabilities"], 1))

# 真正执行该动作后，传入实际结果，而不是模型预测：
# memory.observe(event_id, observation, action, actual_feedback,
#                actual_next_observation, actual_terminal, prediction)
```

`age_only` 保留全部条件坐标，只让真实误差调整经验时效。`scope_only`、`adaptive`、`uniform_bank` 都保留用于检查本次未奏效的条件选择，不能删除它们的负结果。此配置建议是在本轮结果之后作出的工程选择，不是另一次独立确认。

## 文件

- `MATH.md` / `contract.json`：实验前数学模型和固定矩阵。
- `adaptive.py`：实际权重程序和记忆状态。
- `run1/initial_program.pt`：可加载初始权重，不含运行经验。
- `RESULTS.md`：完整结果、有效部分与具体缺陷。
- `run1/result.json`：全部任务/组件均值。
- `run1/*/*.jsonl.gz`：实际行动、预测、误差更新前状态、参考分配和反馈。
- `run1/stored_review.json`：原始记录、误差递推、分配公式和成绩的只读复核。
- `run1/mechanism_diagnostics.json`：结果后的只读动作区分度诊断；不进入模型。

本轮是结构化数值任务中的固定权重经验适应，不是通用语义归因、SLEEP 参数巩固或胜过训练好的 RL。当前缓存和状态管理针对固定参数；后续训练接线不是本轮内容。V234 旧源码、权重和原实验未改。
