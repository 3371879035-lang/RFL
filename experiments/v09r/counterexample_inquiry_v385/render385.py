"""Render measured native/audited numbers without filling unavailable cells."""
from audit385 import E,K,AR,ROLES,js
from pathlib import Path
def main():
    r=E/'run2';rep=r/'report';sm=js(rep/'summary.json');q=sm['counts'];ad=sm['accepted'];cfg=js(r/'start.json')['cfg'];end=js(r/'train_end.json');ck=js(r/'exit.json');dc=js(r/'channel_diagnostics'/'summary.json');rows=[js(rep/f'{i}.json') for i in cfg['sources']];L=[];out=L.append
    def duo(f):return ' / '.join(str(f(k)) for k in K)
    def fmt(v):return f'{v:+d}'
    out('# V385｜实测数字和证据入口');out('')
    out(f"正式修复版完成 {end['waves']} 波，实践 {end['seconds']:.2f} 秒；独立整套试用和冻结测量在此之外。审计 {sm['roots']:,} 个来源内无重复的起点（同一来源的 U/T 与各方法共享任务，不另乘组数）。")
    out('');out('| 阶段 | 普通来源－任务起点 | 实际模拟步（含共用分支及测量） |');out('|---|---:|---:|')
    for ph in ('practice','trial','blind'):
        v=sm['physical'][ph];out(f"| {ph} | {v['opened']:,} | {v['steps']:,} |")
    out('');out('U/T 表示相同八个来源继承的均匀／定向历史。下面每格依次列 U / T。所有条件新改法原先都会保持，两旧预测对该请求的净期望都不为正。')
    out('');out('## 模型实际付费试了什么');out('| 选验方法 | 实付完整替代路线步 | 实走票数 | 其中旧一步 J≈0 | J≈0 时实走补救 | 所有补救 | 所有损害 | 内外同请求匹配对 |');out('|---|---:|---:|---:|---:|---:|---:|---:|')
    for a in AR:
        out('| '+a+' | '+' | '.join(duo(lambda k:q[k+'_paid_'+a][f]) for f in ('steps','n','near_zero_j','zero_j_gain','gain','harm','matched_pairs'))+' |')
    out('');out('## 后来能否做对：不筛来源的候选 vs 独立整套试用后的行为');out('净数 = 不损失已有成果并补回指定目标的次数 − 损害已有成果的次数，不是总分、成功率或因果概率。父策略为 0；除下表列出的作用域外，任务照常运行。')
    out('| 方法 | 新请求 | 第三拍实际执行改变 | 补救 | 损害 | 净差 | 正试用、可留用来源数 | 留用后冻结净差 |');out('|---|---:|---:|---:|---:|---:|---:|---:|')
    for a in ROLES:
        items=[duo(lambda k:q[k+'_blind_'+a][f]) for f in ('requested','changed_execution','gain','harm','net')]
        items+=['不部署','不部署'] if a=='unverified' else [duo(lambda k:ad[k+'_'+a]),duo(lambda k:q[k+'_retained_'+a]['net'])]
        out('| '+a+' | '+' | '.join(items)+' |')
    out('');out('uniform 随机选验；single 半数随机、半数按旧的一步试验价值；group 半数随机、其余尽量找模型所提条件的内外两个新起点。terminal_only 和 pooled 使用 group 同样的真实新票：前者只按终局校验可信度，后者在行动时抹掉条件。unverified 的行动只由假设出生时的历史决定，不用该假设随后实试结果。')
    out('');out('## 能不能复制所提的新条件');out('| 方法 | 提出的卡（含不足一批的尾部） | 完整批次卡 | 至少2内1外实试的卡 | 实试联合预测优于旧解释 | 盲测联合预测优于旧解释 | 盲测只看终局优于旧解释 | 盲测内外都有数据 | 盲测范围内比外面净效果好 | 前瞻练习和盲测均复现正方向 |');out('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for a in AR:
        ff=['completed_window','tested','trial_joint_pos','held_joint_pos','held_y_pos','held_both','held_separation_pos','trial_and_held_separation_pos']
        out('| '+a+' | '+duo(lambda k:q[k+'_'+a+'_discovery']['births'])+' | '+' | '.join(duo(lambda k:q[k+'_'+a+'_tests'][f]) for f in ff)+' |')
    out('');out('这些是「每一批、每个请求」的问题实例：同一个猜想可能多次出现，每张卡的评价也会用到相同的冻结任务。数量不是独立统计样本；条件本身未随机指定，结果不称为原因概率。')
    out('');out('## 训练时长，而非只看终点');out('同一冻结测量集、各时间点当时已经试完的知识；不根据这些数挑检查点，不等于四次独立试验。')
    out('| 方法 | 起点净差 | 10分钟净差 | 20分钟净差 | 约30分钟净差 | 10/20/30分钟后新请求数（先U后T） |');out('|---|---:|---:|---:|---:|---|')
    for a in AR:
        item=[duo(lambda k:dc[k+'_'+a+'_'+st]['net']) for st in ('0','600','1200','final')]
        nr=duo(lambda k:', '.join(str(dc[k+'_'+a+'_'+st]['requests']) for st in ('600','1200','final')))
        out('| '+a+' | '+' | '.join(item+[nr])+' |')
    out('');out('## 每个来源配对结果：未经筛选的 group − 对照');out('| 来源 | 对 uniform 净差（U/T） | 对 single 净差（U/T） | group 整套试用净差（U/T） | group 留用后盲测净差（U/T） |');out('|---|---:|---:|---:|---:|')
    for row in rows:
        qq=row['counts'];out('| '+str(row['source'])+' | '+' | '.join(duo(lambda k:fmt(qq[k+s]['net'])) for s in ('_versus_group_uniform','_versus_group_single','_trial_group','_retained_group'))+' |')
    out('');out('## 原本存在多少机会？');out('在 eligible 现场、至少有一个合规请求的局面数：'+duo(lambda k:q[k+'_opportunities']['sites'])+'。事后确实至少有一次许可内的无损补救：'+duo(lambda k:q[k+'_opportunities']['rescuable'])+'。这是假设事先知道所有终局才可达到的计数，不代表模型事先应当知道该怎么做。')
    out('');out('完整逐来源结果、每个假设预告的公开条件/事后观察标志及真实内外计数，见同目录 report/0.json 至 report/7.json。按训练时长和中间观察/终局对数证据分解见 channel_diagnostics/summary.json。')
    out('');out('第一次正式尝试 run1 因浮点伪差异在共同第1波结束前中断，不能作性能结果；修复说明在上一级 CORRECTION.md。')
    with (r/'TABLES.md').open('x',encoding='utf8') as f:f.write('\n'.join(L)+'\n')
if __name__=='__main__':main()
