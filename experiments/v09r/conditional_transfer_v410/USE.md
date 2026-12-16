# V410冻结学习组件：只需要Python和NumPy
解压整个包，保持目录结构。它是局部热过程控制任务的推断组件，不是LLM、仿真器、整套通用RFL或新原因标签。三元候选为(时刻,原请求,替代请求)，得到的联合回执为(0至3的可见事件,相对原方案的终局效用差,目标差)。模型没有接触未选方案的回执。下文省略的 run_paired_whole 由使用方在真实任务或本工程的仿真器执行，独立扰动不可重复当作新证据。
```python
from actor410 import Actor
actor = Actor('.', source=0, track='U')
# 普通程序已经实跑且未达标；成功不调用本接口。
options = actor.slate(public_trace, submitted_actions, goal_bit, legal, rng)
if options:
    trial = actor.after_failure(public_trace, goal_bit, options).start('cross')
    obs = run_paired_whole(options[trial.q], disturbance=0)
    a = trial.after_probe(obs)
    first = run_paired_whole(options[a], disturbance=1)
    second = run_paired_whole(options[a], disturbance=2)
    keep = trial.after_two_whole_tests(first, second) # -1=保持原方案
```
对照 self 只允许亲试项更新，common 不按两操作之间的关系调节，sham 在未试项使用过去一条匹配回执，mask 不读该回执，direct3 三次均试同一先验首选。old_* 固定V409，archive_* 只用旧练习拟合读取器。训练、账本、验收明细留在项目目录，部署包不带模拟器、盲考答案或原生轨迹。
