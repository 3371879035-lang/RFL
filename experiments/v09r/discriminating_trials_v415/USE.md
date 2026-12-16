# 在别的控制器外试用 V415
随包的 NumPy 模型是一种**失败后的实试决策组件**，不是独立运行游戏的模型。需要兼容的公共轨迹和六个合法原子候选；目前只在本研究的两条模拟任务线上检验。底层控制器没有写入这个包。运行时只需 Python 与 NumPy。

    from actor415 import InquiryNet
    from runtime415 import Inquiry
    model = InquiryNet('long.npz')
    case = Inquiry(model, failed_public_trace, goal_bit, six_legal_atoms, q_index, actual_q_receipt)
    plan = case.question()  # 事先明确亲试内容、两个备选及各类回执下会做什么
    A = plan['trial']
    B = case.after_actual_probe(env.try_whole(A))        # env 是调用者的真实任务接口，不在包里
    retained = case.after_actual_followup(env.try_whole(B))

每个原子是 [时刻, 可替换的实时请求, 新请求]；两步候选由不同时刻的两个原子组成，第二步须读经过第一步后的实际运行状态。每张票都应在新扰动上实跑，使用同扰动原操作和参照来形成回执：[局部影响类别，终局效用差，目标位差]。空留用方案代表继续原操作。表中的 16 个预测符号由 features414.symbol 编码。预测不可以充当真实回执。当前只学会了在有限的公共候选语言内提问、预测、用实践选动作；没有人写入真实原因、虚构额外反馈、或替模型规定何时放弃复试。
