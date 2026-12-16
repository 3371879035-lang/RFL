from report409 import *
def main():
 O,BC,C=[P/z for z in sys.argv[1:4]];diag=j(P/(O.name+'_numerical_diagnosis.json'));d=diag['counts'];orig=j(O/'audited.json')['sources'];cr=j(C/'audited.json')['sources'];r=total(cr,'room');n=r['n'];top=total(cr,'n');rv=j(BC/'rotation.json')['sources'];names.update(raw_open='旧公式全部合法提问',raw_six='旧公式六项提问')
 N={'open_value':'稳定公式全部合法提问','six_value':'稳定公式六项提问',**{k:names[k] for k in ('raw_open','raw_six','direct3','mask_open','self_open')}}
 lines=['# V409b｜纠正“分数尾数不同，所以模型觉得这个试验更好”的假象','',f"**定位。** 在原独立开放盲测的 {d['n']} 个失败里，旧写法有 {d['old_out']} 次出圈。将同一失败、同一真实历史、同一组预测按数学等价的非负改选收益重算，有 {d['oldout_and_all_zero']} 次出圈发生在**所有合法提问的预测行动增益都精确为0**的任务。因为浮点加总共同基线的尾数不同，原来才出现严格的数值名次。真正有预测优势的出圈剩 {d['newout_exact_strict']} 次。全根上两个式子减去共同基线后的最大数值误差为 {diag['max_equivalence_error']:.3g}。这是已定位的数学实现问题，不是证实有效因果因素。", '',
 f"原测试中上述末位差案例，旧开放策略相对旧六项在实跑终局的较好/较差次数为 {d['tiny_win']} / {d['tiny_loss']}；没有因为落在这类案例就扣分。另按新根真正亲试检验修复后果，不用原测试没采过的候选推测。", '',
 f"**独立复核。** {top['ordinary']} 个新首局、{n} 次可调查失败，在完全相同的成本、候选与扰动下跑两种公式。旧写法选出圈 {r['raw_out']} 次，新写法 {r['outside']} 次，其中 {r['outside_strict']} 次新写法确有严格预测优势。两方法选择的开放试验共有 {r['new_q_differs']} 根不同，{r['all_stably_zero']} 根全部合法提问都没有预测改选收益。严格预测优势仍不是实测效益。", '',
 '|留用流程（出题权限 / 计算方式）|出圈提问|留用有益 / 有害 / 净平|在线每根效用增量|目标达成|轮换效用增量|','|---|---:|---:|---:|---:|---:|']
 for k in cr[0]['roles']:
  v=total(cr,'roles',k);lines.append(f"|{N[k]}|{v['qoutside']}|{v['help']} / {v['harm']} / {v['flat']}|{v['gain']/n:+.6f}|{v['goal']/n:.2%}|{v['rot']/n:+.6f}|")
 lines+=['','|稳定开放减右方|每根真实增量差|较好 / 较差 / 持平|8来源正 / 负 / 平|1+2+5轮换差|轮换来源正 / 负 / 平|','|---|---:|---:|---:|---:|---:|']
 for key in cr[0]['pairs']:
  k=key.split('-')[1];v=total(cr,'pairs',key);lines.append(f"|对{N[k]}|{v['sum']/n:+.6f}|{v['win']} / {v['loss']} / {v['tie']}|{sides([x['pairs'][key]['sum'] for x in cr])}|{v['rot']/n:+.6f}|{sides([x['pairs'][key]['rot'] for x in cr])}|")
 lines+=['','**原主实验有没有被这个问题改变？** 原先所有六个分支真的跑过，可在不补新轨迹的前提下，只改查询排序，保留各自的实试回执、条件提名及验收。']
 for k in ('decision_value','learned'):
  v=total(rv,'numerical',k);nn=v['n'];lines.append(f"- {names[k]}：同样 {nn} 个根，改了 {v['changed']} 次问题，真实留用效用较好 / 较差 {v['win']} / {v['loss']}，每根净差 {v['native_gain']/nn:+.6f}；轮换净差 {v['rot_gain']/nn:+.6f}。保留原权重，并未借盲测重训。")
 lines+=['','每组3次成对试验，实际回合、步骤、在单个真实回执之后做出的候选选择、两次验证后的留用，都可从 C1 的原始轨迹重建。数值修复去掉了没有意义的选问偏好；它不保证选出的新改法更好，也不解决历史经验如何迁移的全部问题。']
 (P/'CORRECTION_RESULTS.md').write_text(txt(lines),encoding='utf8')
if __name__=='__main__':main()

