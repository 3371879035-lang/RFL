# 使用冻结的 V409
补充的数值修正版在同一包；给完整合法选项列表传入 `mode="stable_open"`（全部合法试验）或 `"stable_six"`（前六项），二者只改询问时的价值排序，其余操作/验收照旧。`open_value` 是未修复的原版本，用于对照；后效学习的 `learned` 主版本也保留，不伪装成在新公式下重新训练。修复不通过人为设门槛判断试不试。
仅需 NumPy，适配本地热过程公开轨迹/请求/扰动协议；不带仿真器，不是大语言模型。8个来源×U/T各一份实际学得的历史、回执预测和提问权重。每波成功的普通任务不运行调查。先让B在任务跑完，再把失败轨迹传给本包。
```python
from agent409 import Policy
p = Policy(folder, source, track)
six, all_options = p.slate(path, submitted_requests, goal, legal_at_4, rng)
if six:
    s = p.begin(path, goal, six, mode="learned")
    # 另一研究条件：s=p.begin(path, goal, all_options, mode="open_value")
    # 用该模式对应的 options 实际执行 options[s.q]，取得 o0
    a = s.after_probe(o0)
    # 分别在两个新扰动实际执行同一个 six[a]，取得 o1, o2
    picked = s.after_two_trials(o1, o2)  # -1表示维持原程序
```
一次回执依次是：局部事件类别、相同扰动下相对普通程序的终局效用差、对当前目标的达成差；由真正的处理/原程序/参照运行产生。路径和请求约定见原实验。开放提问模式可能询问不在六个留用候选之内的操作，但只在经过两次实试的六项之一和不改之间选择。相同程序在各扰动可给出不同结果；不能把预测值当测量。六项模式还提供 decision_value、information、uniform、mask_receipt、direct_repeat；开放模式另有 six_value、open_info、six_info、open_uniform、mask_open、self_open、direct3。随机组须传入预先均匀抽取的 random_choice。包用于复现和研究下一版，不由成功加载证明逐局优于已有方法。
