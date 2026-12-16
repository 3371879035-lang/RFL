from results428 import *
import csv
names=dict(adaptive='模型自选＋条件行动证据',fixed_target='固定重试目标＋同一新读法',fixed_contrast='固定试另一法＋同一新读法',coin='公开随机选＋同一新读法',untrained_info='按未经校准的信息/步选',self_masked='自选同轨迹、遮行动额外证据',fixed_masked='固定目标、只加目标分数',ordinary='普通累计补练（两次都练目标）',self_ordinary='自选同轨迹的普通累计',self_raw='自选、不缩放证据幅度',self_jointread='同自选路径、将工况也计作改法证据',old427_paid4='V427固定目标＋一次普通目标确认',two_old='到原两次平手即按旧过程决定',two_ordinary='到原两次平手即按普通累计决定')
ps=lambda x:f'{x:.1%}'
def fmt(x):return f'{x:+.6f}'
def vv(x):return ' / '.join(fmt(a) for a in x)
def makecase(r):
 opt,ft,keep=arm(r,'adaptive');ch=r['routes_by_base'];s8,s9=ft['r8'],ft['r9'];bc=r['base8'];K=('有益','有害','本批未分');tag=['两项都没保住','只保住准时','只保住完好','准时且完好'];maps=r['expect_end_given_base'];rows=[f"**来源 {r['i']}、窗 {r['w']}、轨道 {r['k']}、案 {r['u']}。** 目标是{'准时' if r['g']==1 else '完好'}。目标完整改法编号 {r['target']}，诊断备选编号 {r['contrast']}。",'']
 rows+=[f"1. 两试打平后，模型先为四种可能的原法终态封存问法。实际原法是“{tag[bc]}”，在看任何改后结果前选了**{'目标整套' if not opt else '另一套合法改法'}**。可选两法的预期行动信息为 {r['gain_at_b'][0]:.5f}、{r['gain_at_b'][1]:.5f} nats，对应历史预计成本 {r['expected_cost'][0]:.1f}、{r['expected_cost'][1]:.1f} 步；选择器还经过独立历史实际信息增量的校准。"]
 out=s8['code']%4;pp=np.array(maps[str(opt)])
 rows+=[f"2. 对实际选中的问法，原法已是“{tag[bc]}”时，若目标后来有益/有害，两说**事先**给改后出现“{tag[out]}”的概率分别为 {ps(pp[0,out])} / {ps(pp[1,out])}。这一次确实出现该终态，计分差 {s8['net']:+d}。已知原终态和分数时，有益/有害/未分概率为 {' / '.join(map(ps,s8['score_base']))}；再揭示改后终态，变为 {' / '.join(map(ps,s8['full']))}。这是对目标假说的参考，不把替代问法的得分记给目标。",f"3. 新扰动上再试目标整套：原法“{tag[s9['code']%16//4]}”，目标“{tag[s9['code']%4]}”，计分差 {s9['net']:+d}。该步在原终态及分数之外的证据令有益概率 {ps(s9['score_base'][0])} → {ps(s9['full'][0])}。两个付费步骤共 {r['cost8'][opt]+r['cost9']} 环境步。",f"4. 同轨迹遮行动额外证据的决策值 {fmt(ft['direct'])}，读行动证据后 {fmt(ft['value'])}；最终{'留目标改法' if keep else '继续用原法'}。锁定之后，目标相对原法在两批各16次独立扰动上的净效用和分别为 {r['halves'][0][0]:+d}、{r['halves'][1][0]:+d}。"]
 return '\n\n'.join(rows)
def main():
 res=read(P/'result.json');x=res['primary_ties'];s=res['secondary_ties'];d=x['decision'];t=x['evidence'];v=x['selection'];z=x['stages'];n=x['n'];a=t['adaptive'];au=res['audit'];ct=au['counts'];fi=res['fit'];f2=fi['practice']['held_selector_fit_scale'];stats=a['attribution'];ns=au['selection_cpu_seconds'];pg=res['all_disputes']
 txt=['# V428｜模型自己选试法，得到的真是对改法有用的反馈吗？','',f'8个来源、每来源32窗，共 {ct["ordinary"]:,} 次普通热调度任务，{ct["primary"]} 个事前定义的争议案例，{n} 个两次打平进入主分析（{x["numeric_roots"]} 个不同根）。另有 {s["n"]} 个先前无争议、抽样且双平的案例，不与主组合并。不是从零强化学习、追逐地图训练或因果总体研究。','',f'**先做预测，再亲自实践。** 历史C1的 {fi["practice"]["fit_selector"]["roots"]:,} 个根用来学试哪一法；不同的C2共 {f2["roots"]:,} 个根，把行动证据的更新幅度校准为 {fi["beta"]:.4f}。模型在看任一改法之前为四种原法终态预报两种试法，原法实试后只按该终态决定。主组有 {v["source_conditional_menu_varies_by_base"]}/{n} 案会因原法终态不同而换试法；实际选另一法 {v["adaptive_departs_from_target"]}/{n}，其余重试目标。有 {v["adaptive_departs_from_raw_info"]} 次不同于单纯挑预测信息/步较大的选法。每条路径只看到一个探针的实际反馈，然后在新扰动上实试准备留下的目标。另一对照路径不提供免费训练经验。','', '**问题一：所选试法在查明目标后果上是否更有信息？** 下列是目标假说在另外两批各16次结果上的实测额外对数预测得益（nats，正为改善；不是分数或成功率）。比较的是已知同一次原法终态与得分以后，再看改法终态；采用两种实试的实际成本计价。','', '|试法|选另一法|t8实际步数|t8每40实步增益（两批）|最后确认t9额外增益/案（两批）|','|---|---:|---:|---:|---:|']
 for k in AR[:5]:
  y=t[k];txt.append(f'|{names[k]}|{d[k]["contrast"]}|{y["realized8_steps"]:,}|{vv(y["actual_gain8_per_40_steps"])}|{vv(y["real_log_gain9"])}|')
 txt+=['',f'全主组中，模型在两批结果平均后的原始对数增益上选中较有信息的试法 {v["selects_expost_more_informative_on_mean_two_blocks"]} 次，较差 {v["selects_expost_less_informative"]} 次，两法相同 {v["two_queries_equal"]} 次（这是回看，不能在决策前使用）。t8自选预期额外信息均值 {a["expected8"]:.5f}，实际每案为 {vv(a["real_signed_vs_endpoint_log_gain8"])}。K三类的实际计数，两批分别为 {x["K_counts_by_half"][0]} 和 {x["K_counts_by_half"][1]}；{x["K_halves_agree"]}/{n} 两半标签一致。两次实践累积到可具名有益/有害的行动证据共 {stats["named"]}，其他 {stats["unclear"]} 不作明确归因。判断分量和可能未知保留；有益/有害指有限16次倾向，不是不可变真因。','', '**问题二：把试错成本算进去，最后留下的改法更好吗？** 平均净效用均为被选行动相对沿用原法的差，后32次测量；不是绝对成绩。后两种低成本策略仅供参考，不作等预算比较。','', '|方法|留下改法|t8+t9实际环境步|平均净效用|自选减此方法|','|---|---:|---:|---:|---:|']
 for k in AR:
  p=d[k];txt.append(f'|{names[k]}|{p["keep"]}/{n}|{p["extra_steps"]:,}|{fmt(p["future_net"])}|{fmt(p["self_minus"])}|')
 txt+=['']
 for k in ('fixed_target','self_masked','self_jointread','ordinary'):
  y=d[k];txt+=[f'- 对{names[k]}：改变决定 {y["changed"]}，按后32次改好/改坏/持平 {y["better"]}/{y["worse"]}/{y["tied"]}；两半净差 {vv(y["halves"])}。']
 txt+=['',f'同一套条件读法下，自选减固定目标 {fmt(d["fixed_target"]["self_minus"])} = 遮去两者行动额外证据时的路径差 {fmt(z["selection_mask_effect"])} + 两路径行动证据贡献的差 {fmt(z["extra_witness_difference"])}。因此不可直接把选择终局差全算作归因。主组按不同根等权，自选减普通 {fmt(d["ordinary"]["equal_roots"])}；逐一剔除一个来源范围 {vv(d["ordinary"]["leave_one_source_out_range"])}（敏感性，不是置信区间）。','',f'次要原一致双平组 n={s["n"]}，自选减固定目标 {fmt(s["decision"]["fixed_target"]["self_minus"])}、减普通 {fmt(s["decision"]["ordinary"]["self_minus"])}。全部 {pg["n"]} 个原争议含非双平，相对普通 {fmt(pg["method_minus_ordinary_all"])}。不能以某个分层代替整个方法的普遍结论。','',f'**真实开销和边界。** 每个双平策略都支付一次诊断和一次目标确认，次数相同不等于步数必同；主组自选/普通分别实付 {d["adaptive"]["extra_steps"]:,}/{d["ordinary"]["extra_steps"]:,} 步，目标确认单独为 {a["confirmation9_steps"]:,} 步。全部双平案例的两法查询表构造与选择累计 {ns:.3f} 进程CPU秒（不是完整训练或端到端CPU成本）；训练是一次性成本。全部实地采集含选案、额外对照和锁后评估，共 {au["physical"]["episodes"]:,} 个物理回合、{au["physical"]["steps"]:,} 个环境步，耗时 {res["native_wall"]/60:.1f} 分钟。共用原法/参考不重复记入整台机器的账，每策略的步数则完整包含自己应付的份额。所有未来验证在选择和最终决定之后；训练档和V426、V427盲测编号与新根无重叠。','', '[案例](CASE.md) · [主组逐案账本](primary_cases.tsv) · [事前方案](PROTOCOL.md) · [公式](MODEL.md) · [附加同路径对照说明](MATCHED_CONTROLS.md) · [完整结果](result.json) · [逐案原始轨迹核对](blind1/audit.json)']
 with (P/'RESULT.md').open('x',encoding='utf8') as g:g.write('\n'.join(txt)+'\n')
 ex=read(P/'examples.json');seen=set();out=['# V428｜沿真实时间读实践反馈','','案例按事先实现的首例显示，正负及未定若存在均保留；所有样本数字见主报告。']
 for nm,tag in [('first_new_action_worse','新增行动证据令决定变差'),('first_new_action_improved','新增行动证据令决定改善'),('first_changes_without_longrun_difference','决定变化、后32次净差为零'),('first_contrast_with_nonzero_target_specific_evidence','模型选择另一套作为探针'),('first_selected_contrast_but_specific_evidence_undecided','试过另一套仍没有足够证据')]:
  r=ex[nm]
  if r is not None and r['root'] not in seen:seen.add(r['root']);out+=['','## '+tag,'',makecase(r)]
 with (P/'CASE.md').open('x',encoding='utf8') as g:g.write('\n'.join(out)+'\n')
 with (P/'primary_cases.tsv').open('x',encoding='utf-8-sig',newline='') as h:
  wr=csv.writer(h,delimiter='\t');wr.writerow(['root','source','track','window','case','goal','test8_is_contrast','cost8','cost9','as_read_t8','as_read_t9','logodds_action_8','logodds_action_9','posterior_helpful_after8','posterior_helpful_after9','direct_value','new_value','keep_self','keep_fixed','keep_ordinary','target16_first_total','target16_last_total'])
  for f in sorted((P/'blind1').glob('verified_*.json.gz')):
   for r in json.loads(gzip.open(f,'rt',encoding='utf8').read()):
    if not r['tie'] or r['stratum']!=1:continue
    o,v,a1=arm(r,'adaptive');wr.writerow([r['root'],r['i'],r['k'],r['w'],r['u'],r['g'],o,r['cost8'][o],r['cost9'],v['r8']['code'],v['r9']['code'],v['r8']['specific_log_odds'],v['r9']['specific_log_odds'],v['r8']['full'][0],v['r9']['full'][0],v['direct'],v['value'],a1,arm(r,'fixed_target')[2],arm(r,'ordinary')[2],r['halves'][0][0],r['halves'][1][0]])
if __name__=='__main__':main()
