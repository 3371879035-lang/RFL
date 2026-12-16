# V406 可复用组件：新猜想的提出器，不是新的整套控制器

`propose406.py` 和已拟合的 NumPy 权重/经验计数可独立读取；产生的是一个**待验证的操作**，不是已经过关的答案。只加载可信本地 pickle。文件名中的源号和线别用于取回自己的学习经历，不是模型的输入。配套执行器和普通任务策略仍是 V405。

将本目录置于 Python 模块路径，解压包同目录启动 Python。例如：

```python
import pickle
from propose406 import options
with open("0/matched_targets.pkl", "rb") as f:
    heads = pickle.load(f)                 # source 0 的 U/T 两个独立拟合结果
# before = {"tr": 已完成失败回合的逐步公开记录, "sub": 实际发出的请求序列}
opts = options(before, initial_legal_mask)
(t, old_action, new_action), predicted_gain = heads["U"]["next"].choose(
    before["tr"], public_goal, opts, 1)
```

实际使用：在一次自然失败后，将普通程序在时刻 t 确实请求 old_action 时才改为 new_action，其他部分不变。要在新的扰动中把整套改后程序和原程序都运行，并有实际参照；本次小试只有在实得效用高于原程序时才给它回访执行权。另用未参与选择的后续扰动判断是否反复有效。默认运行 V405 并不会自动安装本组件。

每个源的 `first_probe.pkl` 是首轮旧配对数据训练的过程/历史提议头；`matched_targets.pkl` 是用同一批新练习分别学习“原失败局的效果”(same) 及“下一新扰动的效果”(next) 的两个头。权重、特征定义和同/异条件实际比较见本目录代码与报告。它只能提出实际经历过的某个时刻上的一次动作替换，不是通用因果发现器。

