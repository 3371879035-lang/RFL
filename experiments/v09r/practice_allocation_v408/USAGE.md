# 使用 V408 的冻结策略
解压后仅需 NumPy。研究对象是热过程仿真的反馈调查部件，不包含仿真器、既有普通程序B，也不是通用大语言模型。每个来源（0–7）和经历线（U/T）独立保存。离线历史不包含新任务验收答案。
  
从 `portable408` 导入 `Policy`。每波新任务前从自己模型的 `history` 均匀抽16个不同历史根，调用 `W=policy.prepare(roots)`。普通程序先真实运行，已达标不调查。首局失败时，用自己的可见轨迹、实际请求、可行掩码和随机源调用 `policy.slate(path,submitted,goal,legal,rng)` 得到预先规定的四个真实可试操作；不足返回空，不虚构改法。随后：
  
1. `s=policy.begin_failure(W,path,goal,options)`，先真试 `options[s.q]` 作诊断；
2. `a=s.after_diagnostic(receipt0)`，在下一个新扰动真试整套 `options[a]`；
3. `b=s.after_first_whole(receipt1)`，用另一新扰动真试整套 `options[b]`。若 `b==a` 就是复试，否则是试替代改法；
4. `j=s.after_second_whole(receipt2)`，`-1` 表示保留B，其他返回值只会是a或b。另跑新的环境交互来检验最终选择，不能拿预测充当回执。
  
每份回执是在同一扰动下，原程序B、改法和参照真实运行得到的三个数（公开事件类别、终局效用差、当前目标达成差）。事件定义与配对效用见 `learner407.effect`。若要复现消融，`begin_failure(...,process=False)` 的策略不接收本次事件类别，但保留历史背景及实际终局反馈。训练数据量、时序、真实成本和留用效果另见实验结果，不由是否能加载权重代替。
