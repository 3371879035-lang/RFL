"""Human-readable field and mechanism results, not used to train or choose a policy."""
import sys,json
from pathlib import Path
def main(out):
    def rd(n):return json.loads((out/n).read_text(encoding='utf8'))
    r=rd('results.json');pr=rd('process_only_readback.json');m=rd('purchase_motives.json');c=rd('contract.json')
    tr=r['training'];f=r['field'];mets=r['metrics']['504'];paired=r['paired']['504'];ev=r['claims']['504'];n=r['rows']
    def bnd(a,d=2):return '—' if a is None else f'{a[0]:+.{d}f} [{a[1]:+.{d}f}, {a[2]:+.{d}f}]'
    names={'self':'自主提问','same_fee_unread':'同题同费但不读','direct':'同网络直接送验','ordinary_fit':'单独训练普通补练','ordinary_shared':'同网络只许普通补练','force_read':'强制其最佳问题、读','force_unread':'强制其最佳问题、不读','ordinary_force_read':'强制普通补练、读','ordinary_force_unread':'强制普通补练、不读','copy_old':'强制普通补练、复述旧结果','entropy_read':'强制信息量最大的问题','old_direct':'既有直接送验对象','hold_A':'保持 A 原案'}
    lines=['# V456 实测｜猜想能否经得起自己的实践','',f'一次本地训练和冻结盲测，不按盲测结果重训。采样加优化 {tr["seconds"]/60:.1f} 分钟（实际参数更新段 {tr["update_seconds"]/60:.1f} 分钟，两网络共同用时），训练 {tr["streams"]:,} 个双任务流、{tr["roots"]:,} 个不同根；两个 {c["params"]:,} 参数网络从同一权重各更新 {tr["steps_per_net"]:,} 次。另用 {f["seconds"]/60:.1f} 分钟冻结测试，{r["streams"]} 个新双任务流，在保持、切换干扰规律下各跑一次，共 {n} 个配对场景。下文的分母不是独立种子数；区间按 {r["clusters"]} 个采集窗/分片整块配对自助抽样，单次网络初始化。','',
    '## 先看反馈是否改变了实践','', '| 比较（主预算 504 步） | 改送验对象 | A 最终采用不同 | B 最终采用不同 | 两任务后续较好 / 相同 / 较差 | 两任务外部效果差 ×1000 [描述性95%区间] |', '|---|---:|---:|---:|---:|---:|']
    for nm in ['self - same_fee_unread','force_read - force_unread','ordinary_force_read - ordinary_force_unread','ordinary_force_read - copy_old','self - ordinary_fit','self - direct','self - old_direct']:
        d=paired[nm];u,v=nm.split(' - ');lines.append(f'| {names[u]} − {names[v]} | {d["nominations"]} | {d["deploy_diff_A"]} | {d["deploy_diff_B"]} | {"/".join(map(str,d["better_same_worse"]))} | {bnd(d["delta_per1000"])} |')
    lines+=['','同题同费指买入完全相同的实践、最初收费和环境扰动相同；接下来是否送验会改变总费用和 B 的机会。较好/较差按两任务之后的普通应用判断，不按当次是否猜中或送验次数判断。','',
            '## 分清解释、改变行动和最终效果是三件事','',
            '| 决策 | 有回执的场景数 | 概率损失：试前 → 试后（低为好） | 盲测平均对数证据增量 nats [区间] | 最可能猜想改变 | 两个不同普通实践银行的方向一致率 |',
            '|---|---:|---:|---:|---:|---:|']
    for nm in ('self','force_read','ordinary_force_read','entropy_read'):
        if nm not in ev:continue
        d=ev[nm];lines.append(f'| {names[nm]} | {d["n"]} | {d["priorloss"]:.4f} → {d["postloss"]:.4f} | {bnd(d["loglift_nats"],4)} | {d["top1"][2]} | {d["replicate_sign_agreement"]:.1%} |')
    lines+=['','与“复述旧结果”对照：对原案和普通对象再做同一问题，实际新旧回执相同 '+f'{r["copy_old"]["same"]}/{n} 次。预测重现不等于弄清对行动有用的差异。','',
          '### 当公开终局同样打平，知道过程还额外有用吗？','',
          '以下是同一已买试验离线回放：完整新反馈减去只给终局差。没有重新选问题或重训。','',
          '| 路径 / 真实终局 | 场景 | 过程增加的对数证据 nats [区间] | 改送验 | 改 A 采用 | 后续两任务差 ×1000 [区间] |','|---|---:|---:|---:|---:|---:|']
    for nm in ('self','force_read','ordinary_force_read'):
        for k in ('all','actual_outcome_tied'):
            d=pr.get(nm,{}).get(k,{})
            if d.get('n',0):lines.append(f'| {names[nm]} / {("全部" if k=="all" else "只看当次打平")} | {d["n"]} | {bnd(d["extra_process_nats"],4)} | {d["nominated_diff"]} | {d["A_adoption_diff"]} | {bnd(d["paired_delta_per1000"])} |')
    lines+=['','## 同预算普通应用和实际成本','',
          '同一指标：A、B 相对各自原案的后续普通外部效果取平均，乘 1000 便于阅读。不是胜率、不是百分比，也不是训练提分斜率。','',
          '| 主预算 504 | 主动/安排提问 | 改法对改法 | A 送验 / 采用 | B 送验 / 采用 | 平均实花步数 | 后续效果 ×1000 |','|---|---:|---:|---:|---:|---:|---:|']
    for nm,v in mets.items():
        lines.append(f'| {names[nm]} | {v["asked"]} | {v["candidate_v_candidate"]} | {v["A_verified"]} / {v["A_deployed"]} | {v["B_verified"]} / {v["B_deployed"]} | {v["paid_mean"]:.1f} | {v["both_per1000"][0]:.2f} |')
    lines+=['','### 不把花钱本身算作获取信息','',
        '| 预算 | 自主买入 | 所有可能回执都准备送验同一对象 | 后一种且仅付费已有预测收益 | 实际听了后改了送验 | 自主−普通补练后续 ×1000 |','|---|---:|---:|---:|---:|---:|']
    for bu,d in m.items():
        p=r['paired'][bu]['self - same_fee_unread'];e=r['paired'][bu]['self - ordinary_fit']
        lines.append(f'| {bu} | {d["bought"]} | {d.get("prepared_one_nomination_for_all_receipts",0)} | {d.get("cash_only_nonsensitive",0)} | {p["nominations"]} | {bnd(e["delta_per1000"])} |')
    lines+=['','因为 B 可负担时会做预定的送验，如果它被预测不划算，花钱阻止 B 本身就可能有表面优势。上表第 4 列不归功于反馈。','',
      '## 一次实践如何影响判断','',
      '按读取顺序列出主预算自主路径第一个有利和不利例（若不存在则不虚构），不是挑最高收益。0 是原案，1/2/3 是不同完整改法；三个概率始终按“左优 / 打平 / 右优”。']
    ex=[v for v in r['example'] if v['contrast']=='self - same_fee_unread' and v['kind'] in ('better','worse')]
    if not ex:ex=[v for v in r['example'] if v['contrast']=='force_read - force_unread' and v['kind'] in ('better','worse','changed_but_tie')][:2]
    if not ex:ex=[v for v in r['example'] if v['kind'] in ('changed_but_tie','no_change')][:1]
    sign=['未到争议编辑点','到达但未见差异','提交动作不同','实际执行动作不同','争议点下一可见状态不同','随后可见状态不同','左侧更早结束','右侧更早结束']
    def v3(v):return ' / '.join(f'{t:.2%}' for t in v)
    for v in ex:
        tok=v['receipt'];lines+=['',f'- 根 {v["roots"][0]}，路径 {v["contrast"]}。试的是 {v["q"]}，要分清的是 {v["d"]}。实际回执：“{sign[tok//5]}，本次右减左外部差 {tok%5-2:+d}”。试前对该回执的三个似然分别为 {v3(v["p_actual_given_claim"])}；三个猜想概率由 {v3(v["prior"])} 变为 {v3(v["posterior"])}。同费不读时准备送验 {v["pre"]}，读后准备送验 {v["post"]}，四次确认差为 {v["verify_A"]}。两组在 A 的 32 次后续差合计（读 / 不读）为 {v["A_future32_sum"]}，两任务后续效果差 ×1000 为 {v["ordinary_difference_per1000"]:+.2f}。']
    lines+=['','**适用范围：**这验证的是由三种既有改法生成可检验的两两对比，在两种原生扰动规律下付费实践、改变判断、最后整套送验的环节。不证明自己从无到有发明原因，也不证明找到了真正失败原因、在所有任务上学得更快，或效果会随训练时间持续增长。',
       '','[完整数值](results.json) · [过程/终局拆分](process_only_readback.json) · [提问动机拆分](purchase_motives.json) · [训练清单](contract.json)']
    (out/'findings.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main(Path(sys.argv[1]))
