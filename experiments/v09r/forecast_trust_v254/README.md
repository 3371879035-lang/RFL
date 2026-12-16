# V254 | 行动前报两种预测，行动后用实测调整信任
[完整结果与累计曲线](RESULTS.md) · [数学设计](MATH.md) · [冻结神经网络与记忆更新](trust_net.py) · [实际检查点](run1/frozen.pt)

使用方式：按 V253 共有的四个二元选择编码一个完整方案（0..15）。这是该实验的接口，不是通用地图适配层。由外部任务给出当前可行方案，网络先报两种概率再选择，环境真正结束后才更新记忆：
~~~python
from trust_net import TrustNet, EvidenceMemory, winner
net = TrustNet()
mem = EvidenceMemory(net)
# options 是当前可行且已排序的方案；tie 是均匀打平数 [0,1)
features, predictions = mem.predict(options)
ix = winner(predictions[:,4], tie)   # 4: V254 实测信用；0: 原边做边学对照
a = options[ix]
# 在实际环境执行 a，得到真正的二元结局 y 后：
mem.observe(a, y, features[ix])
~~~
特征依序为纯迁移、纯亲试、旧联合、按方案迁移信任、全局迁移信任、条件共享证据。执行不需要隐藏成功率、任务名或“原因”标签。参数始终冻结；记忆可以改变。study.py/readout.py 分别是实际工作量与独立读回程序，本轮数据均已保留，无需重跑。
