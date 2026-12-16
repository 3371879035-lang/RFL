# 独立推理包：在能返回事实回执的小型热过程任务中使用
需求：Python 3、NumPy。解压后在该目录运行。没有联网、评估器、回访结果、梯度训练或模拟器。原任务程序/环境负责运行，模型只提出待试操作；不要把预测当成实际回执喂回。支持八个已研究来源编号0..7和U/T两条任务线，不承诺迁移到其他任务。普通回合成功，不调用以下失败流程。

```python
from actor411 import Actor
actor = Actor(".", source, track)
opts = actor.slate(public_trace, submitted, goal, legal, rng) # ordinary episode already failed
if len(opts) == 6:
    policy = actor.after_failure(public_trace, goal, opts).start("full")
    # actual_trial executes B, the conditional edit and reference on the SAME fresh disturbance;
    # a different disturbance for each of the three calls. Returns [local_category, utility_delta, goal_delta].
    s = policy.after_probe(actual_trial(opts[policy.q]))
    b = policy.after_incumbent(actual_trial(opts[s]))
    predicted_before_running_b = policy.forecast
    retained = policy.after_challenge(actual_trial(opts[b]))
    predicted_after_observation = policy.posterior
    # -1 retains the original program; otherwise use the entire conditionally edited program opts[retained].
```
每个选项是 (时刻,当原请求为某项时,改为另一请求)，不是指定某一整局的正确答案。环境须用先发出的条件整案去运行；裁判事后的真值并非入口。“full”之外支持同预算对照，包括复试“repeat”、三次先验“direct3”、“advance”事前承诺、“plain”直接学习和“mask_second”。若使用“yoked”，start的perm传入实试前已签发的0..5排列。为避免用户为对照准备旧库，V408b历史比较器只在研究运行器中，不包含在此部署包中。
