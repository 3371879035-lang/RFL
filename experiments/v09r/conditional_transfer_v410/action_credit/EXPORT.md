# V410b 可执行对照
本包包含V410的六项读出及V410b可选择的分歧决策层。旧actor410.Actor和冻结V410结果不变。新actor410b.FeedbackActor与USE.md中Actor具有相同的构造与行动顺序。示例：
```python
from actor410b import FeedbackActor
agent = FeedbackActor('.', source=0, track='T')
opts = agent.slate(trace, submitted, goal, legal, rng)
if opts:  # 已观察到普通程序未达标
    trial = agent.after_failure(trace, goal, opts).start('mixed')
    first_result = run_paired_whole(opts[trial.q], 0)
    a = trial.after_probe(first_result)
    test1 = run_paired_whole(opts[a], 1)
    test2 = run_paired_whole(opts[a], 2)
    kept = trial.after_two_whole_tests(test1, test2)
```
mixed只在跨项(c)与仅亲试(s)分歧时按学得的后效差作出选择；live只学实际旧提名与后效，rotated只学历史真实扰动的重排。还可请求 self/cross/common/constant/direct3/self_two/cross_two。除末尾的两个旧验收对照外，若q==a，第一次整案的效用差只计一次；q≠a绝不算作a的实试。权重来自另一个时期的源内读出和跨来源共享的小型选择头，不包含新测试答案。可运行不代表已证明通用或一定胜过简化策略。
