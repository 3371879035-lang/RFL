# V242：时间与范围信用拆分的负结果

2026-11-15。真实执行40960回合、45056动作；参数更新0。6项新测试、首次native、首次NumPy存储复核均退出0。

**单独拆分时效与共享范围，没有稳定解决退步。不能把结构更清楚说成效果更好。**
- 规则反转后32回合，V241原方法53.91%，条件化拆分55.08%；只有2个种子提高、5个持平、1个降低。
- 局部反转后，同样从72.27%到72.66%，但随机反转从43.75%降到42.58%，两步任务全程从64.84%降到64.55%。
- 全局时间信用明显更差：规则反转48.05%、局部反转63.28%。局部反转未变化情境的后64回合成功率各组均91.30%；变化情境V241为66.48%、条件化拆分64.21%、全局时间信用56.36%。
- 因此不能直接用全局近期误差替代条件化时间信用，也没有证据把Z项称为唯一错误。保留全部结果，不采用它作为已解决版本。

## 全部固定窗口（成功率%）

### first32

|任务|v235_age|v241_outcome|factor_profile|factor_global|
|---|---:|---:|---:|---:|
|contextual|87.11|82.03|82.03|82.03|
|continuous|55.08|51.17|50.39|50.39|
|stochastic|57.03|52.73|54.69|54.69|
|delayed|47.66|42.97|43.36|43.75|
|rule_reversal|81.25|73.83|73.83|73.83|
|goal_reversal|79.30|83.20|83.20|83.20|
|hidden_context|44.14|42.97|43.36|44.14|
|localized_reversal|78.52|75.78|75.78|75.78|
|stochastic_reversal|57.03|54.69|55.08|54.69|
|nuisance_shift|82.42|78.52|78.91|78.91|

### middle32

|任务|v235_age|v241_outcome|factor_profile|factor_global|
|---|---:|---:|---:|---:|
|contextual|92.58|92.58|92.58|92.58|
|continuous|64.45|66.02|64.45|64.84|
|stochastic|72.27|69.92|71.09|71.48|
|delayed|74.22|64.45|64.06|67.97|
|rule_reversal|90.23|90.23|90.23|90.23|
|goal_reversal|86.72|87.11|87.11|87.11|
|hidden_context|41.80|44.14|43.36|41.80|
|localized_reversal|91.02|90.62|90.62|90.62|
|stochastic_reversal|73.44|67.97|67.58|66.02|
|nuisance_shift|91.80|91.80|91.80|91.80|

### post_early32

|任务|v235_age|v241_outcome|factor_profile|factor_global|
|---|---:|---:|---:|---:|
|contextual|88.28|88.28|88.28|88.28|
|continuous|72.27|70.70|71.48|71.09|
|stochastic|72.27|72.27|72.27|72.27|
|delayed|81.25|76.95|76.17|76.95|
|rule_reversal|61.72|53.91|55.08|48.05|
|goal_reversal|90.23|90.23|90.23|90.23|
|hidden_context|47.27|45.70|46.88|48.05|
|localized_reversal|74.61|72.27|72.66|63.28|
|stochastic_reversal|44.53|43.75|42.58|41.02|
|nuisance_shift|83.98|87.89|87.89|87.89|

### last32

|任务|v235_age|v241_outcome|factor_profile|factor_global|
|---|---:|---:|---:|---:|
|contextual|91.41|91.41|91.41|91.41|
|continuous|76.95|76.95|76.95|76.95|
|stochastic|69.92|68.36|68.75|69.14|
|delayed|78.91|75.00|74.61|74.61|
|rule_reversal|90.23|86.33|86.72|87.50|
|goal_reversal|89.06|89.06|89.06|89.06|
|hidden_context|47.27|44.53|44.14|46.48|
|localized_reversal|86.33|85.94|83.59|85.16|
|stochastic_reversal|60.16|59.38|54.30|59.77|
|nuisance_shift|92.97|92.19|92.58|92.19|

### all

|任务|v235_age|v241_outcome|factor_profile|factor_global|
|---|---:|---:|---:|---:|
|contextual|89.84|88.57|88.57|88.57|
|continuous|67.19|66.21|65.82|65.82|
|stochastic|67.87|65.82|66.70|66.89|
|delayed|70.51|64.84|64.55|65.82|
|rule_reversal|80.86|76.07|76.46|74.90|
|goal_reversal|86.33|87.40|87.40|87.40|
|hidden_context|45.12|44.34|44.43|45.12|
|localized_reversal|82.62|81.15|80.66|78.71|
|stochastic_reversal|58.79|56.45|54.88|55.37|
|nuisance_shift|87.79|87.60|87.79|87.70|

## 后续诊断

本轮负结果促使进一步比较分布能量评分与实际反馈均值误差。精确恒等式及另立的V243固定实验保存在：
[V243数学推导](D:/强化反馈学习/RFL-CausalChase-v0.3-dense-20261009/experiments/v09r/mean_temporal_credit_v243/MATH.md)。V243不是对本轮重跑；采用新种子、只改时间评价目标，使用本轮不变factor_profile实现作配对对照。

[原始结果](D:/强化反馈学习/RFL-CausalChase-v0.3-dense-20261009/experiments/v09r/temporal_credit_v242/run1/result.json)；[完整存储复核](D:/强化反馈学习/RFL-CausalChase-v0.3-dense-20261009/experiments/v09r/temporal_credit_v242/run1/stored_review.json)。

这8个种子的工程实验不等于普遍效果确认。原始轨迹、代码、预算和失败/负结果不改。
