# 连接已得到的权重（不重新训练）
 
工作目录为本文件所在目录，使用项目现有 Python 环境和 PyTorch。只须保留上一轮依赖与本次的结果目录。所有完整运行目录都是一次性的；为了看结果，不要重新启动训练。 
 
以下是新控制器的两个决策时点。existing_adapter 的各项是既有热调度接口返回的批量值，不是让调用者提供标签或正确动作。U 与 T 是两条分别训练的历史；source 要使用与控制器相同的来源。
 
~~~python
from policy397 import FeedbackPolicy
p = FeedbackPolicy("second2/0", "U")
# x：当前能够观察到的数值特征；b：原早期请求；goal：给定目标；legal：可发出的早期请求。
early, precommit = p.request(x, b, goal, legal, mode="respond")
# 真正发送 early。到较晚一步，从环境读取 o4、o5、以及它对前一步的实际执行 did。
late_request, comparison_codes = p.respond(x, b, early, goal, list(zip(o4, o5, did)))
# late_request 中 None 表示这个回合已结束；其余为应发送的真实动作 0..3。
~~~
 
- respond 始终沿用原来的早期请求，后一步根据真实回执决定。achieved 允许改早期，拟合的是冻结后续策略实跑的效用差。这只是可选的候选；不能因为提供了接口就说它在每个来源都应使用。实际试用选中的整套策略记录在 second2/<source>/choice_before_blind.json。
- 代码 5 与请求 None 不同。5 表示采用到时才能看见的现场默认请求，即便提前选定“按默认做”，环境的默认动作仍然可依状态而变化。precommit 对照是早先决定用哪种请求规则，不是剥夺对照执行默认动作的权力。
- 不向控制器提供共同参照终局 B、原做法的事后实际终局 C 或另一动作的真实后果；这些只在单独付费调查时用于形成或检验猜想。
- 闭环训练仍在 experiment397c.py、scope397b.py、second397v2.py 和 questions397b2.py。policy397.py 是将当时得到的响应网络拿出来用的推断入口，不声称单靠两个推断方法就实现整个研究。reload397.py 用落盘权重和盲测前公开输入重算了原本发出的命令；A、B 的实际相符计数分别见 run1/reloaded/results.json 与 second2/reloaded_by_action/results.json。
- 扩展到新环境时，当前向量/合法请求/行动回执适配器、模拟器能重置同一起点的假设都需要重新处理；上述代码不是已在真实世界验证的通用控制器。

B 的首次严格重载比对发现 33 个默认动作的等价编码不同，程序代码不逐字相同；按实际发送的动作及其原始路径 ID 核对，五种方式的物理请求均相符。见 reload397_by_action.py。
