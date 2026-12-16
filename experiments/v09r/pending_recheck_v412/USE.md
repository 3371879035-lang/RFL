# 可独立运行的 V412 模型
解压，在该目录运行 Python 3 + NumPy。包不含环境、评估器、训练集上的未来标签或网络服务。针对本研究公开的热过程任务接口；部署包提供8个实验来源×U/T的基底模型和同一份新权重；不是通用控制器。

```python
from actor412 import Agent
from memory412 import fingerprint
agent = Agent(".", source, track, role="full")
agent.start_panel()  # 新的独立时间流才调用；不要每次失败重置记忆
# 先正常运行，成功不调查。若失败且有六个合法条件改法：
session = agent.start_failure(root_id, public_trace, goal, six_edits)
ticket = (root_id, session.q)
for recv in (session.after_probe, session.after_second):
    obs, base_path, edited_path = actually_run(ticket)  # 不同试验用不同新扰动
    fp = fingerprint(base_path, edited_path, lookup_original_edit(ticket), obs)
    ticket = recv(obs, fp)
obs, base_path, edited_path = actually_run(ticket)
fp = fingerprint(base_path, edited_path, lookup_original_edit(ticket), obs)
updates = session.after_ticket(obs, fp)
# updates 是 {原始任务标识: 本任务的留用项}；-1为原程序。
# 若 ticket 指向较早的任务，必须取回那个任务的原始程序＋同一个条件改法，不能在当前任务上代试。
```
同一失败流每六个可调查案例组成一个研究单元；成功不占位置。原始轨迹/悬置的程序由调用方保管，执行器用同扰动上的原、改、参照构造实回执（局部变化类别、净效用差、目标差）。该接口不读取其后的八次计分回访。可自运行的对照还有 v411、pre、recipient_only、unlinked、similar；等时机随机分支需要实验调度器，不伪装成独立策略。
