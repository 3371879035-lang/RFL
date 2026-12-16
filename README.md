# RFL｜强化反馈学习研究归档 · v549

[研究索引](INDEX.md) · [项目原说明](README_ORIGINAL.md) · [核心代码](src/) · [测试](tests/) · [实验](experiments/) · [归档范围与校验](ARCHIVE.md)

本分支保存研究暂停在 v549 时的代码与证据，不覆盖 master。研究问题是：在相同试错成本下，学习者能否利用实践反馈判断哪些未试方案值得尝试，哪些已验证的经验应该保留或撤回？

## 从哪里读起

- [v534 dispatch](experiments/v09r/chain_value_formal_rfl_v534/)：VERIFIED FORMAL_PASS，17/17 正式统计终点通过。结论仅适用于该任务，不代表空间追逐已经通过。
- 原生空间追逐：[v544 白盒诊断](experiments/v09r/whitebox_base_rate_spatial_rfl_v544/) → [v545 条件救回排序](experiments/v09r/conditional_rescue_rank_spatial_rfl_v545/) → [v546 记忆改判价值](experiments/v09r/memory_action_value_spatial_rfl_v546/)。冻结权重在 v546/dev。
- 续研入口：[v547 同源终选](experiments/v09r/homologous_terminal_spatial_rfl_v547/) → [v548 历史准入](experiments/v09r/memory_admit_margin_spatial_rfl_v548/) → [v549 时点分离](experiments/v09r/timepoint_memory_spatial_rfl_v549/)。v549 为 VERIFIED STOP_PILOT，不是正式通关。

## 恢复研究

先读 v549 的 PILOT.md、README.md、RESULTS.json 和 autopsy.json。保持实验相对路径，在兼容的 Windows Python 环境中安装 NumPy、SciPy 等依赖，核查本地库来源后进入 v549 目录运行 `python -B audit549.py`。新实验使用独立目录，不改写归档。
