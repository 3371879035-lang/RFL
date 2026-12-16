from common414 import *
from actor414 import ARMS
NAMES={'whole':'完整改法，亲试后再选','committed':'同一完整改法，提前定好下一试','atomic':'同一规划器，只能选单步','greedy':'同一完整菜单，先选眼前预期最好的','repeat':'同一完整改法，固定复试','uniform':'同一完整菜单，随机试','v411':'原 V411 边做边学'}
def run():
 out=H/'blind1';z=read(out/'metrics.json');n=z['counts'];ch=z['credit'];F=z['flow'];fit=read(H/'fit1'/'exit.json');teach=read(H/'teach1'/'exit.json');pr=z['prediction'];sp=z['space'];G=n['eligible'];C=n['census'];op=z['census'];tot=Counter()
 for a in teach['workers']:tot.update(a['counts'])
 L=['# V414｜当两种完整改法确实不同，实际反馈能否帮模型选下一步？','',
  '主比较是一对模型共用同一训练权重、同一批失败、同一次初试、同一可选菜单，也都实际支付三张票。唯一区别是最后一张票：一方按亲自试到的结果决定，另一方必须在结果揭晓前锁定。两方最后都要根据自己真正执行过的整条方案来决定是否保留。因而两者之差是“读取这次实试来决定下一试”的增量，不包括放宽模型权限。','',
  f"旧库有 {fit['roots_old_new'][0]:,} 个练习失败；按固定种子重建的 16 轮抽样实际读到 {read(H/'fit1'/'draws.json')['old_distinct_rows_drawn']:,} 个不同旧案例；新增 {tot['ordinary']:,} 个普通首局、{fit['roots_old_new'][1]:,} 个能调查的失败，执行 {tot['compound_trials']:,} 次真实双步方案。两条规则合起来作为一个方案执行，第二条读的是已经被第一条改变过的轨迹。每个来源按上限约半小时（或先到 96 波）收集练习，整体采集墙钟 {teach['wall']/60:.2f} 分钟；预测器 {fit['parameters']:,} 参数，固定 16 轮拟合（读取/拟合 {fit['wall']/60:.2f} 分钟）。这些时间不是底层控制器梯度训练时间。",'',
  f"新盲测八个来源、两条模拟任务线，{n['ordinary']:,} 个普通首局、{n['failed']:,} 个失败、{G:,} 个可调查失败。成功不触发。各组 {z['cost']['whole']['tickets']:,} 次配对实试；八个新扰动在留用锁定后评估。{C} 个事先按普通抽样位置确定的失败对全部候选做了独立回访。盲测墙钟 {read(out/'exit.json')['wall']/60:.2f} 分钟。",'',
 '|同场方法|每个可调查失败的平均净效用|平均目标位变化|有益/有害留用|保留双步方案|含普通与实试的环境步/失败|','|---|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  a=F[arm];ct=z['cost'][arm];L.append(f"|{NAMES[arm]}|{a['net']/G:+.6f}|{a['goal']/G:+.6f}|{a['useful']} / {a['harmful']}|{a['pair_kept']}|{(ct['ordinary_steps']+ct['paid_steps'])/G:.2f}|")
 L+=['','## 从反馈到行动','',f"与提前锁定对照相比，实际回执改变了 {ch['B_change']} 次最后的试验，改变了 {ch['keep_change']} 次最终留下的整条操作。八次回访的平均净效用比较：{ch['better']} 好、{ch['worse']} 差、{ch['tie']} 同。两组累计差 {ch['sum_gain']:+.3f}，除以 {G} 个失败是 {ch['sum_gain']/G:+.6f}。将前后各四次回访分开，累计差分别为 {ch['half1_gain']:+.3f}、{ch['half2_gain']:+.3f}。",'',
 f"完整组第一次试自己提出的方案后，有 {ch['neutral_cases']} 次终局中性（效用和目标都没变）。其中 {F['whole'].get('neutral_then_repeat',0)} 次复试同一完整方案，{F['whole'].get('neutral_then_return_s',0)} 次改试原 V411 在共用第一票后提名的普通方案，{F['whole'].get('neutral_then_other',0)} 次另选新方案；若重合按复试优先计。这里中性不是成功，也不是判死刑。在终局中性的案例里，真实回执与不读回执相比：改问 {ch['neutral_B_change']} 次、改留 {ch['neutral_keep_change']} 次，净效用累计差 {ch['neutral_net']:+.3f}。",'',
 f"完整组首个自选改法为双步的 {F['whole']['pair_A']} 次，其中 {F['whole']['pair_A_both_fired']} 次两条指令确实都在该次执行中触发。模板或设想本身不算经验，实际抽样才算。",'',
 '## 真有整条才存在的后果吗？','',f"在完整普查的 {sp['pairs']:,} 个双步候选-案例（{sp['trials']:,} 次同扰动回访）里，{sp['nonadditive']:,} 次真实终局效用变化不等于两个单步效果相加，其中 {sp['positive_with_neither_positive']} 次是两个单步都不为正但组合为正；反向（单步都不为负而组合为负）也有 {sp['negative_with_neither_negative']} 次。有 {sp['second_trigger_enabled']} 次第二条原本单独不触发但组合后触发，{sp['second_trigger_disabled']} 次相反。即便如此，未测过的组合不能自动认为有用。", '',
 f"对这些双步候选的八次平均效用，网络直接预测整条方案 MSE {sp['direct_error']/sp['pairs']:.6f}，把对两个单步的预报相加 MSE {sp['add_error']/sp['pairs']:.6f}，一律预测 0 为 {sp['zero_error']/sp['pairs']:.6f}。这些是预测指标，不是留用收益。",'',
 '|普查内同一批候选的预测对象|读自选实试前→读后：16 类对数损失|前→后：目标翻转 Brier|','|---|---:|---:|']
 for ky,nm in [('all','全菜单'),('different_program','不是该实试也不是共用第一试的其他改法'),('same_A','这次刚试过的同一改法')]:
  a,b=pr[ky+'_pre'],pr[ky+'_post'];L.append(f"|{nm}|{a[0]:.6f} → {b[0]:.6f}|{a[1]:.6f} → {b[1]:.6f}|")
 L+=['', '误差均是越低越好。先在每个任务内平均，再跨任务；汇总的四个潜在反应模式不等于四个真实原因。','',
 '## 错过和来源差异','',f"在 {C} 个普查案例中，有候选在前四次和后四次回访都严格优于实际留用：完整组 {op['whole']['twice_better_exists']}，预先锁定组 {op['committed']['twice_better_exists']}，原 V411 {op['v411']['twice_better_exists']}。完整组其中 {op['whole']['twice_better_never_tried']} 个至少有一条它三票都未试的此类改法。这是同一真实案例的未把握机会，不是说它事前应该知道正确答案，也不是独立因果标签。",'',
 '|完整组相对哪一组|平均净效用差/失败|八个来源 正/负/同|','|---|---:|---:|']
 for arm in ARMS[1:]:
  ds=[v['net']['whole']-v['net'][arm] for v in z['by_source']]
  L.append(f"|{NAMES[arm]}|{(F['whole']['net']-F[arm]['net'])/G:+.6f}|{sum(x>0 for x in ds)}/{sum(x<0 for x in ds)}/{sum(x==0 for x in ds)}|")
 L+=['',f"共原生执行 {z['physical']['episodes']:,} 个回合、{z['physical']['steps']:,} 步（包含共同裁判和相同程序复用的物理调用）。这些不是独立科学样本。保留全部七组、失败、零结果和实际付费轨迹。底层控制器未改，不是通用因果归因、开放式程序生成或跨任务族迁移的证明。",'',
 '入口：MODEL.md（模型与贝尔曼推导）、PROTOCOL.md（事前预算与对照）、blind1/metrics.json（分来源/例子）、blind1/audit.json（由原生记录重建）、fit1/exit.json（真实训练），feedback414.zip（可加载组件）。']
 (H/'RESULTS.md').write_text('\n'.join(L)+'\n',encoding='utf8')
if __name__=='__main__':run()
