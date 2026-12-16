# 使用边界
这是“在一局真实失败后，利用历史预测完整改法、用自己的实试决定下一次试什么”的 V414 组件，不是自带模拟器的独立通用控制器。运行依赖：Python、NumPy。调用者给出原控制器、它已失败的公开轨迹、目标、六个合法单步改法以及共用的第一次实试结果。训练权重不需继续改动即可在同一输入协议中使用。

    from actor414 import Actor
    from runtime414 import Inquiry
    model = Actor("response_profiles.npz")
    case = Inquiry(model, trace, goal, six_atoms, q, actual_q_receipt)
    A = case.propose()
    # 在同一任务上用新扰动执行完整 A，同时运行原操作及同扰动参照
    B = case.follow(actual_A_receipt)
    # 再用不同扰动执行完整 B，不能拿推演代替真实回执
    retained = case.finish(actual_B_receipt)

每条原子操作是 [时刻, 被替换的请求, 新请求]。双步方案的第二条必须读取受第一条影响之后实际产生的请求；不能先在原轨迹打两个补丁再把效果相加。receipt 是 [局部影响类别, 相对原方案的终局效用差, 目标位差]。局部影响 0 未触发、1 触发但未见执行/状态差异、2 执行动作变化、3 可见状态变化；两步的真实触发位置参与衡量。返回空方案代表保持原控制器。没有执行→没有回执→没有采纳。组件不负责从语言中推断人为因果解释，也不宣称对陌生任务自动迁移。
