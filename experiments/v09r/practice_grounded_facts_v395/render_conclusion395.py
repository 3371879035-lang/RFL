from pathlib import Path as P
import json
D=P(__file__).resolve().parent
def x(p):return json.loads((D/p).read_text(encoding="utf8"))
a=x('run1/readout/all.json');m=a['metrics'];e=x('run1/exit.json');f=m['forecast'];s=m['service'];h=x('run1/feedback_only_readout/all.json')['metrics'];bl=m['blind'];c=x('orient1/readout/all.json')['metrics'];phys=a['cost'];n=lambda k,sc,n:m[sc][k+'/'+n]
def both(fn):return ' / '.join(str(fn(k)) for k in ('U','T'))
def signed(z):return f'{z:+}'
brier=lambda k,role:round(f[k+'/'+role]['brier_sum']/f[k+'/'+role]['event_entries'],4)
p=lambda k,role:signed(bl[k+'/'+role]['net'])
T=f"""# V395｜反馈是否真的改变了学习者的下一步？

在既有热调度模拟器、8个来源、U/T两种相关历史上，完成 {e['practice_seconds']/60:.2f} 分钟实际训练（{e['waves']}波）。冻结原基础控制器；训练的是解释和选择改法的模块，不是整套基础网络，也不是追逐地图的纯RL/反馈组重赛。大表见 [TABLES.md](TABLES.md)，[分来源和时间点](by_source.csv)，[现场反馈及方向错误的数学和实测](LIVE_RESPONSE.md)。下面的U/T顺序不变。

## 1. 模型自己买的实践，能改变它下一次想弄清什么

从当时知道的信息，利用实走历史提出哪一步的两个动作会带来不同传感读数或回执，先押注，再实试。正确配对的记录预测过程事实 Brier 为 **{both(lambda k:brier(k,'aligned'))}**，把同一对候选的过程记录在训练起点之间打乱后是 **{both(lambda k:brier(k,'scrambled'))}**（低好）。不让模型看到未来实现，预测终局则要把未知的未来事实积分掉。同分但过程确有差别的未见方案对有 **{both(lambda k:m['actual_cells'][k]['ties_with_different_measured_process'])}** 个；不是全都应受到同一个奖惩。

做了只改变一个环节的只读干预：在原网络、终局结果、所有题目和试验预算不变的情况下，把新增校准记录对于“现场视野/历史视野谁报得准”的区分信息拿掉。原条件下完整复现已提交的提问。10/20分钟后各抽的下一波合计，每种历史 256 张配对试验票，**{both(lambda k:h['next/'+k]['different_tested_root_pair_question'])}** 张的起点、方案对或要查的问题不同。终点留出中也有 **{both(lambda k:h['blind/'+k]['changed_requests'])}** 个完整方案选择发生变化，但这一个信任通道带来的实际净差仅 **{both(lambda k:signed(h['blind/'+k].get('net_observed',0)))}**。这是固定权重对校准通路的反事实，不代表把所有历史或过程学习拿掉的差别。

一个可核对的例子：U 的 2713017418 号起点，模型在自己的任务失败后追问“第5步，两种改法的温度差是否大于 −1.5”，而去掉这批校准信息时，会在同起点同方案对追问第7步的温度。真实第5步读数分别为0和2，差−2；两条路径的终局事实却完全相同。这一回答在行动前由只看当前的视野赋予约 9.6% 概率、由含历史的视野赋予约 32.0%。它是能用来更新可信度的观察，不是“温度导致本次失败”的证明。

## 2. 会检验过程，尚不等于定向调查胜过普通补练

主试验合计 {phys['episodes']:,} 条实际完成分支、{phys['steps']:,} 步（另记上游和预览成本）；人在这轮实验没有替学习者逐次挑病例。每种历史的失败定向与普通补练之间付费配对数相同，各为 **{both(lambda k:m['paid'][k+'/D']['n'])}**。普通组也有历史、参数学习和同样的修正/退回权。失败定向组实际服务相对原控制器的累计净差 **{both(lambda k:signed(s[k+'/D']['net']))}**，普通补练组 **{both(lambda k:signed(s[k+'/O']['net']))}**；完整训练步数不能当成独立样本量。

同批未见任务数 **{both(lambda k:bl[k+'/prior']['n'])}**。最新尚未自动留用的完整定向程序相对原控制器是 **{both(lambda k:p(k,'aligned/shadow'))}**，配错过程记录 **{both(lambda k:p(k,'scrambled/shadow'))}**，只预测终局事实 **{both(lambda k:p(k,'terminal/shadow'))}**，等量普通补练 **{both(lambda k:p(k,'ordinary/shadow'))}**。各自经过独立试用并允许留下旧策略后，定向/普通分别是 **{both(lambda k:p(k,'aligned/selected'))}** 和 **{both(lambda k:p(k,'ordinary/selected'))}**。不以优于一个较弱标量头代替优于强对照；不把复盘的问题变多当成功。

## 3. “收到反馈却行动更差”，有一部分确实是实现错误

独立的局内响应试验 B 用反了相对效用：记录按“自然延续、备选”排列，行动读取了相反的差值。将这一路径从头分离，在新的 D 任务中保留同权重的正反对照。未见起点2560/2697上，正确方向相对执行反向分别 +256/+226；但相对强自然延续只有 0/−11。不能把修好符号当成学习收益。真正的新对照是方向始终正确、同一批新起点上的练习前/后：每种历史1,120个自己新增的配对试验之后，223/297个新局面换了请求，练习后相对练习前净差 +8/+8。U在八个来源中三个来源净提高、其他持平；T有一个来源变差、三个提高、四个持平。现场读实际回执而非事前按分布选，在相同的学后权重下是0/+4。不把这些条件性结果称为普遍优势。

**现在可以精确说薄弱处：** 在可改善的126/128个起点中，学后现场响应实际抓住21/13；61/61处排序最靠前的备选本来能帮忙，却没有采用；44/54处压根没排对有用的备选。在没有任何更好动作处又确实各改坏21/24次。这不是“更大胆”或“加训练时间”一个参数的问题。

## 4. 另一种改法也做了实试，没有因为数学上漂亮就留下

用同一段真实历史、同等训练量，分开学“可能出现哪两个结果”和“哪个行动产生哪个结果”，并对真正出现不同结果的案例单独重复练习。相对普通联合预测头，组合改法的完整程序净差 **{both(lambda k:signed(c[k+'/factored_conditional:flat_joint']['net']))}**，没有胜出。T 中不改模型、只针对不同事实重放，虽然方向归属准确率 {c['T/flat_joint']['direction_correct']/c['T/flat_joint']['facts_differ']:.1%}→{c['T/flat_conditional']['direction_correct']/c['T/flat_conditional']['facts_differ']:.1%}，整套策略反而相对强对照少获益。不用提高子指标的理由去替换旧方案。

**研究决定。** 保留正确的备选−自然方向、实测历史、可被推翻的问题、同起点实际对照和完整方案试用。暂不把失败定向选择或分解预测头升为默认。下一项直接研究“同一个改法在哪些现场条件下才值得做”：让模型自行选正反预期相冲的真实情形，分别跟原做法配对实试，再在未见起点试完整改法。自然延续也应当作为正式可留用的对手，而不只作为统计参照。要检验的是假设被结果纠正，以及下次能否少误改、少错过；不是通过调阈值让某个分数看起来最好。

范围是可重置的有限模拟器、固定感知量与两个具体决策时点；共享历史的U/T不是16个独立总体。本轮没有从通用强化反馈学习降级成单个打分器的胜负，也没有宣称通用机制已经完成。
"""
with (D/'RESULTS.md').open('x',encoding='utf8',newline='\n') as out:out.write(T)
print('Wrote RESULTS.md')

