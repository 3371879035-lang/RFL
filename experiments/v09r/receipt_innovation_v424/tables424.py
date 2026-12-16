from report424 import *
import json
NM={'full':'V424 完整回执','matched':'V422 同练习重拟合（自行选题）','frozen':'冻结V422读同一题','v423':'V423原读法、同一题','unread':'V424付票但遮整张回执','read5':'同一V424只见终局符号','read8':'同一V424见8类、遮历史条件','typed':'独立训练仅8类','sign':'独立训练仅5种符号','practice':'本案普通补练，按亲试均值','stop':'t4停手（少一票）'}
def fmt(x):return f'{x:+.6f}'
def render(o):
 d=read(o/'result.json');s=read(o/'start.json');ex=read(o/'exit.json');fit=read(P24/'fit2'/'exit.json');first=read(P24/'fit1'/'start.json');va=read(P24/'fit2'/'validation_innovations.json');iv=read(o/'innovations.json')['result'];tx=['# V424｜在同一份历史预判上，单独核算真实回执带来的改判','',f"8来源×12窗×U/T两路径。普通开局{d['counts']['ordinary']:,}、失败{d['counts']['failed']:,}；资格和给票沿用原共同前段。原未决和已有支持分别获票{d['counts']['funded0']:,}、{d['counts']['funded1']:,}。每个获票案实际只对选定的一套整改执行一次t5；决策封存后另做32次独立实践，对原动作和两套整改配对计效用。生成盲测{ex['wall']/60:.2f}分钟。下面的数是每案的平均配对效用差，不是追逐地图分数、胜率或达到某水平所需时间。",'',f"实体交互总数（含普通、干预和为测量而做的配对环境运行）：{d['physical']}。合计不是独立样本量。训练不再收集地图对局，而是重用两批旧档案中的真实练习：{first['train']:,}个训练案次、{first['validation']:,}个获票留出案次；每案三个锚点重开并不独立，训练与留出的不同数字根号分别{fit['training_unique']:,}与{fit['validation_unique']:,}，两集合无交叉。回执概率由分折拟合的两个神经网络预测；留出负对数似然{fit['probability']['held_receipt_logloss']:.5f}；直接沿用历史5类概率并均分四种零类别为{fit['probability']['historical_logloss']:.5f}，后者是简单初始化，不是V422的整个模型。完整/独立8类/独立5类的行动头均按留出行动差误差选择第3轮（考察3、9、18、30轮），不是所有训练已经饱和。",'','## 各场景','']
 for g,group in [('open','原未决'),('supported','原已有支持')]:
  v=d['result'][g];n=v['n'];tx+=['### '+group+f'｜{n:,}案次','']
  if n==0:continue
  tx.extend([f"不同数字根号 {v['unique_ids']:,}，均值下有任一可选改法和原动作不等的案次 {v['reachable_unequal']:,}；共花 {v['steps']:,} 末次验证环境步（停手除外）。最大模型内居中误差 {v['max_center_error']:.2g}。",'','| 方法 | 对t4停手的效用/案 | 留用整改案次 | 完整V424减此法 | 行动不同 | 完整好/坏/同 |','|---|---:|---:|---:|---:|---:|'])
  for key,name in NM.items():
   m=v['methods'][key];k=v['new_minus'].get(key);tx.append('| '+name+' | '+fmt(m['vs_t4'])+' | '+str(m['adopt'])+' | '+('— | — | — |' if not k else f"{fmt(k['mean'])} | {k['changed']} | {k['better']}/{k['worse']}/{k['equal']} |"))
  tx+=['', '| 配对比较 | 实测差/案 | 两半未来 | 按源正/零/负 | 固定来源内重抽窗口的95%描述区间 |','|---|---:|---|---|---|']
  for name,z in [('完整−匹配V422',v['new_minus']['matched']),('完整−不读',v['new_minus']['unread']),('只见符号−不读',v['stages']['read5--unread']),('同一模型8类−5类',v['stages']['read8--read5']),('完整−遮历史条件',v['new_minus']['read8']),('完整−单训8类',v['new_minus']['typed']),('单训5类−匹配V422',v['stages']['sign--matched']),('完整−V423',v['new_minus']['v423'])]:
   ss=np.asarray(list(z['by_source'].values()));tx.append(f"| {name} | {fmt(z['mean'])} | {' / '.join(map(fmt,z['halves']))} | {(ss>0).sum()}/{(ss==0).sum()}/{(ss<0).sum()} | {list(map(fmt,z['window_resample_95']))} |")
  tx+=['',f"完整与未读之差：原先非最佳→成为本案可选最佳 {v['new_minus']['unread']['new_best_old_not']} 次；原先最佳→被改成非最佳 {v['new_minus']['unread']['old_best_new_not']} 次。最佳仅以32次后续实测均值及当案合法菜单定义。相对匹配V422的实际改判分解："]
  for name,di in v['departures'].items():
   z=di['detail'];tx.append(f"- {name}: {z['n']} 次，摊到全部案次贡献 {fmt(di['contribution'])}。")
  tx+=['',f"已预期从最后一次实践收获 {fmt(v['mean_expected_value_of_last_trial'])}/案（扣除同资格时未读最优行动估值）；实际回执相对遮整张的实测 {fmt(v['new_minus']['unread']['mean'])}。两者差异衡量模型自身的效用估计，不等价于验证成本。未计任何人为失败处罚。",'','| 最后回执类别 | 案次 | 完整−遮整张 | 把5类细分为8类 | 额外读历史条件 |','|---|---:|---:|---:|---:|']
  cats=['−2','−1','同分、未触发','同分、首触发后不可比','同分、其余未标变动','同分、局部/路径变动','+1','+2']
  for num,z in v['by_observation'].items():tx.append(f"| {cats[int(num)]} | {z['n']} | {fmt(z['whole']['mean'])} | {fmt(z['finer']['mean'])} | {fmt(z['condition']['mean'])} |")
  tx+=['','| 相对起点的预测修正 | 方向项 2C | 幅度项 E | 实际合法行动差MSE减少=2C−E |','|---|---:|---:|---:|']
  for key,foo in iv[g].items():tx.append(f"| {key} | {fmt(foo['direction_2C'])} | {fmt(foo['size_E'])} | {fmt(foo['mse_reduction'])} |")
  tx+=['',f"具体读法留出/盲测不互作标签。此组有 {v['ids_crossing_blocks']} 个数字根号出现在不止一个来源-窗口块。区间是固定八个来源、U/T同窗一起重抽的配对描述区间，不是新任务或全部策略的总体置信保证。", '']
 tx.extend(['## 档案中的同根重开（仅选点练习，不算另一次盲测）','',f"留出练习共 {va['anchors']} 个锚点。每个锚点6次独立重开验证、另24次以后真实结果；同根乘积估计同一案件的两次独立验证在行动差修正上能复现多少。",'','| 修正 | 平均修正平方 | 不同重开的平均乘积 | 后续合法行动差MSE减少 |','|---|---:|---:|---:|'])
 for n,z in va['result'].items():tx.append(f"| {n} | {z['size_E']:.7f} | {z['cross_restart_product']:.7f} | {fmt(z['mse_reduction'])} |")
 tx+=['','复现的是预测变化，不代表原因真实；同一猜想可以是有用的候选而不是唯一原因。完整研究还需要主动换问、迁移及多轮留用验证。首次训练启动器在两个回执概率网训练完毕后因路径下标错误退出。保留 fit.log、fit1，不重训它们；修复启动器从两个已落盘权重恢复，三个价值头在 fit2 里首次完成。','', '[数学模型](MODEL.md) · [事前范围](PROTOCOL.md) · [机器可读结果](exam1/result.json) · [预测修正诊断](exam1/innovations.json) · [可运行包](feedback424.zip)']
 (P24/'RESULTS.md').write_text('\n'.join(tx)+'\n',encoding='utf-8')
if __name__=='__main__':render(P24/'exam1')
