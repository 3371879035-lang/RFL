# V234：已经能运行的手写权重反馈核心

本轮只处理手写网络，不修改或继续训练此前的模型。**已写出实际权重、保存可加载模型，并完成一次有限实验。不是只设计结构，也没有等待随机初始化后的训练来赋予全部功能。**

## 实际交付

- `network.py`：显式权重构造、神经前向和实际事件记忆。
- `run1/initial_program.pt`：可加载的初始权重，**131 个参数，41 个非零**。所有参数均先清零再按公式赋值，无随机剩余部分、无预训练权重。
- `MATH.md`：实验前推导；`contract.json`：实验前的任务、版本和预算。
- `RESULTS.md`：实际成绩和暴露的问题。
- `run1/*/*.jsonl.gz`：全部实际动作、实际结果、行动前预测与引用的历史事件。
- `run1/delayed_401/example_memory.json`：一份真正经历过任务后的记忆，可与固定权重一起恢复。

网络写入的是：条件差异计算、动作身份匹配、事实保持、目标读出、多步实际转移传播和动作分布。经验、任务规律和实际结果仍来自运行后的记忆，不存于初始权重。

## 信息与行为流

    公开数值观察 + 当前目标 + 真实事件记忆
      → 用写好的差异权重寻找相关事件
      → 保留不同实际后继作为不同分支，不先平均成虚构后继
      → 用同一个权重化传播算子连接后续结果与较早动作
      → 对候选动作形成分布并真实执行一个动作
      → 只把实际观察到的结果写回事件记忆

没有随机的采用/审批头、置信度禁行、失败动作永久黑名单、额外惩罚、梯度裁剪或优化器。探索按同一条公开的动作分布进行。事件身份一致性用于避免把同一实际经历复制成多份证据，不是行为审批。

这是一个**带外部事件记忆的神经程序**，不是把所有经验塞进 131 个参数。注意力归一化、最大池化和有限次递推由架构执行；这些算子的输入映射、度量、事实/目标读出、延迟传播和策略缩放有实际编写的权重。任务生成器不进入网络前向，也没有用隐藏正确动作作输入。

## 使用已保存模型（不启动实验）

```python
import json
import sys
from pathlib import Path
import torch

root = Path(r"D:\强化反馈学习\RFL-CausalChase-v0.3-dense-20261009\experiments\v09r\weight_program_core_v234")
sys.path.insert(0, str(root))
from network import load_model, EventMemory

net = load_model(root / "run1/initial_program.pt")
memory = EventMemory(net)
observation = [0., 0., 0., 0., 0.]
goal = [1., 0.]
out = net(observation, goal, memory)
action = int(torch.multinomial(out["probabilities"], 1))

# 真实执行 action 后，再将实际得到的事实写入；不要用网络预测填充它。
# memory.observe(event_id, observation, action, actual_feedback,
#                actual_next_observation, actual_terminal)

# 恢复已有实际记忆；不修改模型参数：
rows = json.loads((root / "run1/delayed_401/example_memory.json").read_text())
restored_memory = EventMemory.from_rows(net, rows)
```

当前默认接口：5 个已缩放的数值观测、3 个离散动作、2 个事实结果通道。维度由配置定义；这不是原始图像、自然语言或任意传感器的通用语义理解。当前缓存针对固定权重，不能直接打开梯度就宣称后续训练已经接好。

## 阶段结果的正确含义

冻结权重不等于冻结行为：真实事件记忆变化，行为也变化。本轮证明的是这条局部计算链确实工作，尤其是条件区别和两步结果传播。**没有与训练好的 RL 比较，没有宣称通用算法已经完成，没有完成配对干预归因或 SLEEP 参数巩固。**

源代码、初始权重和这一次 `run1` 都保留原样。后续如果更改算法，应使用新版本和新的实验输出，不覆盖本次正、零和不利结果。
