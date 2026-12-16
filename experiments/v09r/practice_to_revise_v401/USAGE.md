# 使用这批模型
导出目录 `portable/` 自带 NumPy 推理源码、8 个来源 × 2 条轨道各自的权重和历史响应库，以及三个过程解读器。不需要训练框架或模拟器才能就已有观测作出决策。运行实试仍然需要环境，不要用预测或者填写的成功标签充当实际回执。`*_continue.pkl` 是本机保存的完整训练状态，推理用不上。pickle 只用于本研究自己导出的文件。

```python
# 以 portable/ 为导入目录，文件路径也指向 portable/
from adapter401 import Agent
agent = Agent(bundle_dir, source=0, track="U", controller="selected")
ep = agent.begin(public_features, ordinary_first, goal, legal)
# 在原程序规定的早期时刻交付 ep.first_request。
# 每个后续时刻(5..13)，先获得该时刻真实观测，再调用：
request = ep.act(t, obs_with_default, requested_so_far,
                 delivered_so_far, public_observation_at_tick4)
```

**从一次经历学习，而不是只部署平均表现好的策略。** 传入实际到达的历史前缀，让它提出问题并进行下列付费比较。每次 trial 都从同一前缀开始，两臂共用同一个未来扰动，下一次 trial 须换一个扰动。选项 0–3 表示此刻改变请求、以后按普通动作；4 表示从此按普通动作；5 表示本拍普通，下一拍开始交还之前整套试用保留的控制器，并非一直不作为。

```python
q = ep.question(t, obs_with_default, requested_so_far, delivered_so_far,
                public_observation_at_tick4, method="process")
op, compare = q.first_comparison  # op vs 5
# 实跑该对照，返回 ref1（相同扰动下真实参照的终局位）与左右完整回执。
nominee, compare2 = q.nominate(ref1, left1, right1)
# 重新抽取后缀，用 nominee vs compare2=4 实跑；不能把前次对比复用为确认。
kept = q.decide(ref2, left2, right2)
# 在仍可应用/新抽取的后续前缀执行整个被个人实试过的方案。
request = ep.execute_tested(kept, obs_with_default[9])
# 需要更多时点时继续 ep.act(...)
```

完整回执格式是 `(终局结果位, 公开轨迹, 各拍真实提交的请求)`，轨迹每步为 `(9项公开观测, 当地默认请求, 实际执行动作)`。查询要求相同的起点与计划、不同时间的真实结果，外部系统应提供实际运行，不是让用户给“正确动作”或自行编造原因。`adaptive` 是V401最初的粗反馈解读器，`process/coarse/unread` 是V401B同架构、同训练量的三个独立模型。给所有组花一样的实验预算后，后两者只使用相应种类的回执。普通部署不触发问答，不额外花试验次数。

原始日志：`run1/<source>/<panel>_<phase>/native.jsonl.gz`（A），`path_run1/<source>/<panel>_blind/paths.jsonl.gz`（B）。查看结果用 `RESULTS.md`、`analysis401/by_source.csv`、`path_result.json`。本机已有产物不需要重跑：`read401.py`、`score401.py`、`path_score401.py` 是从终局记录核算的只读程序，输出参数须给一个新的位置。程序的同前缀分支依赖这个模拟器可复制状态，不代表现实中可以直接重来，不是纯 RL 五组地图赛。

