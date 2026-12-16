# V408b：在历史建议与亲自试验不同意时作选择
在本地热过程仿真的同一公开状态和回执协议下使用。包内含 V408 的原始权重、16 份独立的新增分歧权重和 NumPy 推理代码，不含仿真器。每个来源/经历线有自己的权重；不代表适配了任意任务。先阅读 USAGE.md 的普通任务及回执约定。

从 `policy408b` 导入 `Policy`，创建模型、准备每波历史、在一个真正的首局失败上建立 `s`。沿用原先两步 `a=s.after_diagnostic(actual0)`、`b=s.after_first_whole(actual1)`，亲自运行被提名的各项。在第二个真实全案回执到达后，**用下面的调用替代**原文件的第4步：

```python
choices, predicted_advantage = policy.after_trials(s, goal, actual2)
j = choices["situated"]         # 本轮研究的、按本局条件仲裁的选择
# 或检验对照：choices["empirical"]、["constant"]、["model"]
```

只用完整过程输入的 `begin_failure`（默认）。返回 `-1` 是不改普通程序；其他编号只可能是亲自整套试过的候选。没有替实际练习和回访造答案。预测优势是待验证的收益差，不是原因概率。四种留用对照共享相同提名/实际回执；不同提名的旧式固定复试基线不由此调用模拟。
