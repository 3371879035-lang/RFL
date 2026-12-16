# 只读复算实况

首次本地只读复算退出 1：`analyze352.py` 的额外回执冗余分组处（首次第 137 行，`frames[tier][key][tuple(prev)][u] += 1`），把“回执→计数字典”误设为直接计数，触发 `TypeError: 'int' object is not subscriptable`。失败发生于写出 CSV/JSON 前。修的是该只读统计的一层分组，任何执行源码、训练权重、选择封定和路径记录未改。原生实验首次 exit 0，不重跑。
