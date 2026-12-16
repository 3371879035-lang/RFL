# 可运行的 V403
本包用于离线可信本地权重，推理只需 NumPy。不要反序列化外来的 pickle。
将解压目录加入 Python 搜索路径。from adapter403 import Model；model=Model(目录,来源编号,"U"或"T")；task=model.begin(公开前缀,普通早期动作,目标,合法动作掩码)。task.enact(slot) 返回整套程序的 .early 和 .next(clock,公共帧,已提交,已执行,起始帧)。inc=task.after(实际任务经历)；成功返回 None。
失败时 inc.ask() 提出干预方案、时刻、状态量、方向及预测概率。以新扰动配对实试该方案和原方案，inc.receive(实际参照终局,尝试轨迹,原轨迹) 读入结果，再问第二题。随后 inc.nominate()，换扰动与原方案对试，inc.retain(...) 才决定留下什么。成功不调用调查。
要复现部分归因测试，使用 Model(目录,来源,轨道,"component_core")，其上游取约10分钟的快照。首题真实测过后，用 inc.propose_component() 从先前实际不同的请求中挑一个；为空表示该族无法归因，而不是证明没有原因。component.enact(0/1/2/3) 分别为原方案、替代、插入单项、撤销单项；四者亲自实试后 component.nominate(参照终局,四条轨迹)，最后独立确认后调用 component.retain(参照终局,原结果,提名结果)。所有新策略真实行动只能见当前公开历史。这个模拟器的接口和有限假设语言并不是通用强化反馈学习完成。