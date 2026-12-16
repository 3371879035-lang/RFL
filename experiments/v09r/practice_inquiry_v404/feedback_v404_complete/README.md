# V404 本地 NumPy 推理包
解压后把目录加入 sys.path。使用可信本地 pickle。from adapter404 import Model；model=Model(目录,个人历史库编号,"U"或"T")。
(1) model.task(当前公开前缀x,原始普通动作b,目标g,合法动作legal)，task.enact(0) 执行默认整套；task.after(实际公开轨迹) 成功返回 None。失败先用返回的 inv.ask() 提出局部假设，在新扰动配对实试替代和原整套，把实际参照终局、替代及原轨迹传给 inv.receive。exp=model.localize(inv)，无可操作的早期差异则为 None。对最早候选0，用 exp.enact(0,p) 的 p=0..3 实跑原、替代、插入、撤回。exp.first(参照终局,四条实测轨迹) 指出第二次重复或改查的候选。再亲自跑这四个操作，exp.second(...) 提名候选位置及整套，独立试后 exp.confirm(参照,原轨迹,被提名轨迹) 决定留不留。
(2) model.ordinary(x,b,g,legal) 是另行验证的新普通任务入口，不先看本局失败。返回 (方案编号,可执行控制器,各组选择,过去案例来源)。.early / .next(...) 即逐步动作。如果此个人历史库的候选策略在独立新任务上未过真实配对，部署默认保持同预算训练的普通父策略。
两入口分别实测，不冒称已在同一自然流把两者串起来或完成通用强化反馈学习。包内不含模拟器或未来答案。