from source423 import *
def main():
 d=read(P23/'exam1'/'swap.json')['result'];f=read(P23/'focus1'/'result.json')['result'];r=read(P23/'matched_replay'/'result.json')['result'];k=read(P23/'exam1'/'lockmap.json')['result'];fp=read(P23/'focus1'/'exit.json');t=read(P23/'matched_fit'/'exit.json');L=[];w=L.append;fmt=lambda x:format(x,'+.6f')
 w('# 同数据强对照、先验交换和新的独立配对');w('');w('## 1. 不是新模型单方面获得了更多练习');w(f"原V422的16参数正式读法也在同样的 {t['roots'][0]:,} 条拟合案例和 {t['roots'][1]:,} 条选点案例上按原目标重拟合。它的权重在主盲测开始前已封存；对同一批已经真实执行的试验，先单独用t4及以前的输入封存问题与决定表，再读回执进行配对复演。不将复演计为新环境试验。")
 for ky,name in [('open','起初未决'),('supported','原已有支持')]:
  z=r[ky]['all'];x=z['pairs']['new--refreshed'];w(f"- {name} {z['n']} 案，V423−同数据V422={fmt(x['mean'])}/案（新好/坏/同 {x['better']}/{x['worse']}/{x['equal']}）。固定成V423的问题，V423−同数据V422={fmt(z['pairs']['new--sameq_refreshed']['mean'])}。")
 w('');w('## 2. 同一个真实问题：验证前价值和回执带来的变化分开换');w('主样本的四格是看到退步后的诊断。随后另取新环境扰动，固定同一套V423问题与同一成本，只真正验证所问一项；两种先验×两种反馈增量的四套决策表都在看到回执之前封存。均以独立的32次未来评估。没有加人工阈值、改变可选行动或重训。各行“纯旧”均指在这个固定问题上的V422读法，不是它自行选题。')
 for ky,name in [('open','原未决'),('supported','已支持')]:
  a=d[ky]['all'];b=f[ky]['all'];w('');w(f"### {name}：主样本 {a['n']}，新样本 {b['n']}");w('');w('| 验证前估计 ＋ 回执增量 | 主样本采用改法 | 主样本−纯旧/案 | 新样本采用改法 | 新样本−纯旧/案 | 新样本好/坏/同 |');w('|---|---:|---:|---:|---:|---:|')
  for old,new,lab in [('old_both','old','旧＋旧'),('old_prior_new_delta','old_prior_new_delta','旧＋新'),('new_prior_old_delta','new_prior_old_delta','新＋旧'),('new_both','new','新＋新')]:
   x=a['methods'][old];y=b['methods'][new];v=y['vs_old'];w(f"| {lab} | {x['adopt']} | {fmt(x['vs_old']['mean'])} | {y['adopt']} | {fmt(v['mean'])} | {v['better']}/{v['worse']}/{v['equal']} |")
  v=a['new_edit_where_old_kept_original']
  if v:w(f"- 主样本中，旧法不改、新法改的 {v['n']} 案：新法给所选改法的平均估值 {fmt(v['estimated_mean'])}，真实32次平均 {fmt(v['true_mean'])}；实测正/负/零 {v['observed_positive']}/{v['observed_negative']}/{v['observed_zero']}。其中 {v['already_chosen_without_receipt']} 案在不给末次回执时已经会作相同修改。按“新法选择而旧法不选择”筛出的局部偏差，不是全体预测偏差。")
  w(f"- 新样本四格的末次实试费用完全一致：每法 {b['steps']:,} 环境步。共用真实验证，不是四次不同训练。")
 w('');w(f"新检验8来源×3窗×双路径，盲测生成 {fp['wall']/60:.2f} 分钟，只在本批主验证一次，不拿这小批追选阈值。与主盲测产生不同幅度或符号均保留。")
 w('');w('## 3. 被锁住的是排序本身，还是证据到行动的转换？')
 for ky,name,sub in [('open','主样本所有原未决','all'),('open','主样本共同意外、V422原锁死','rare_old_locked')]:
  z=k[ky][sub];w(f"- {name} {z['n']} 案，V423仍然锁死 {z['newlocked']} 案；其中 {z['latent_strictly_invariant']} 案的六种排序状态在合法效用表上也全部支持同一行动，其余 {z['newlocked_but_not_latent_strictly_invariant']} 案不是这种严格不变。对后者不能仅从结果断言是先验太重、单次回执不足，还是校准错了。")
  w(f"  相对实际新决策，用一半未来数据估计排序再由同一价值读法选择，在另一半评估的差为 {list(map(lambda x:round(x,6),z['half_swap_rank_decoder']))}；直接按那一半实测价值选择的差为 {list(map(lambda x:round(x,6),z['half_swap_direct_values']))}。两方向次序分别为前16选后16评、后16选前16评；这些都额外知道未来，不是可部署方法。")
 w('');w('[同数据旧对照](matched_replay/result.json) · [主样本交换](exam1/swap.json) · [新样本事先限定](FOCUS.md) · [新样本已核查结果](focus1/result.json) · [排序解码诊断](exam1/lockmap.json) · [主实验](RESULTS.md)。')
 (P23/'DIAGNOSIS.md').write_text('\n'.join(L)+'\n',encoding='utf8')
if __name__=='__main__':main()
