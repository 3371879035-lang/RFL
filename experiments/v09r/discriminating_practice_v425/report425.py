from source425 import *
from selector425 import decompose
from decision_result425 import assess
def report():
 o=P25/'blind1';d=read(o/'audit.json');c=read(P25/'fit1'/'model.json');b=read(P25/'library'/'library.json');t=read(P25/'practice1'/'exit.json');ar=d['primary'];ss=d['secondary'];rs=[]
 for i in range(8):
  with gzip.open(o/f'cases_{i}.json.gz','rt',encoding='utf8') as h:rs.extend(json.load(h))
 fix=assess(rs,c);ex=[r for r in rs if r['stratum']==1];table=lambda zz,nm:zz['controls'][nm]
 def line(s,name,k):
  x=table(s,k);v=s['costs_in_environment_steps_including_whole7'].get(k,None)
  return '|'+ '|'.join([name,str(x['retained']),f"{x['utility']:+.6f}",f"{x['difference']:+.6f}",f"{x['better']}/{x['worse']}/{x['tied_change']}",str(v) if v is not None else '早期参考'])+'|'
 lines=['# V425｜下一次应该试什么：哪些实际反馈能区分猜想？','',f"8 个来源、每源32窗、每窗 U/T 两轨。{d['counts']['ordinary']} 次原任务机会；{d['counts']['screen']} 个进入共同前段的未决案次均亲试 t4/t5。主要分析是其中 {ar['n']} 个二元争议案次（{ar['unique_roots']} 个不同根号），次要分析是事前 1/12 抽取的 {ss['n']} 个同意案次。在本研究中，零是原行动的配对效用差，不是整局分数。",'',f"模型先在 {b['discovery_roots']} 个不同练习根号上发现可区分的历史反应，再到不重叠的 {b['B_roots']} 个根号上估计、交叉检验。新练习8个来源并行，共 {sum(v['windows'] for v in t['workers'])} 窗；完成当前窗计墙钟 {t['wall']/60:.1f} 分钟。新练习根数 {c['C_roots']}。相对直接复试、按终局读、按过程和终局读的权重：{', '.join(format(v,'.5f') for v in c['weights'])}。新练习整窗留出、不碰盲测，预测误差（均方）直接复试 {c['evaluation']['check']['MSE']['direct']:.6f}，混合 {c['evaluation']['check']['MSE']['mix']:.6f}。",'',f"争议中 {ar['certified']} 次选到了在另一批历史上两项检验均为正的候选；{ar['other']} 次选择先试另一个完整改法，余下 {ar['n']-ar['other']} 次直接复试目标。无论选问什么，最终都亲自再试原定目标整体，未扩大最终可留用的菜单。裁决封存以后，用32个独立后续扰动评价留用决定。",'','|争议组策略|留目标数|相对原行动的平均效用|主法减此法|主法较好/较坏/改判但同分|t6+t7 实际步数|','|---|---:|---:|---:|---:|---:|']
 names={'active':'自主选问，读实际回执','repeat':'总复试目标（同一读法）','alternative':'总先试另一改法（同一读法）','uniform':'均匀选问（同一读法）','masked':'照样付费，隐藏 t6，只读最终复核','typed6':'t6 只读八类结果；t7 完整','signed6':'t6 只读有符号结果；t7 完整','terminal':'两次都只读有符号结果','direct_same':'同题，直接按本案真试修订','direct_repeat':'总复试目标，直接按本案真试修订','ordinary_same':'同题，普通补练累计','ordinary_repeat':'两次都练目标，普通补练累计','oldB_one':'旧V424B：只付一次目标复试','old_full':'t5旧完整回执决定（不计t6/t7）','old_eight':'t5旧八类回执决定（不计t6/t7）'};lines.extend(line(ar,n,k) for k,n in names.items());slt={nm:decompose([r for r in rs if r['stratum']==st]) for nm,st in [('primary',1),('secondary',2)]};dump(P25/'selection.json',slt);v=slt['primary'];lines+=['','主法减对照为正表示主法较好；“改判但同分”只数行动不同者，不含相同行动。除单试旧方案及早期参照，对照都付两项真实交互费用。上表不是纯RL总体排序。','',f"**选什么与怎么读分开**：用同一读法，两个问题在 {v['different_final_actions']} 个案次会给出不同的最终行动；实际选问令后果变好 {v['future_prefers_selected']} 次、变差 {v['future_prefers_unselected']} 次、改判但平 {v['tied_despite_different']} 次。相对逐案各半混合（利用已配对的两种真实干预精确积分，不依赖某次掷硬币的手气），选问增益 {v['active_minus_50_50_exact']:+.6f}。",'',f"**同分也可能有信息，但要看对后果是否有用。** t6 自选试验有 {ar['neutral6']} 次有符号结果为零。在同样看到最终 t7 的基础上，相比隐藏 t6，零差使目标预测上移 {ar['neutral6_up']}、下移 {ar['neutral6_down']}、不变 {ar['neutral6_identical']}。"]
 u=fix['primary'];chk=fix['holdout']['all'];lines+=['',f"**已补的机制缺口：选题器必须知道最终读者会不会用这张回执。** 新练习训练后，读者把两种历史读法的权重都降到了零。原选题器却仍有 {chk['original_other']}/{chk['n']} 个留出案次去问读者不会用的问题。我们在没读盲测反馈时单独写下[按判决价值选择实试](DECISION_VALUE.md)，原主实验与对照都不动。修正后在这些留出案次不再旁试；这是学得权重的后果，而不是写死永远不能旁试。盲测争议组原法有 {u['original_unused_sibling_queries']} 次旁试、花 {u['original_steps_spent_on_these_queries']} 个环境步，但即使隐藏这些旁试，数值判断与实际决定一个都不变。本次修正逐案等价于原本就实跑封存的恒复试目标组（不是另一次独立训练）；修正相对原法改变 {u['changed']} 次决定，较好/较坏/改判但平 {u['better']}/{u['worse']}/{u['tied_change']}，平均 {u['new_minus_original']:+.6f}，额外交互步数差 {u['actual_step_difference_new_minus_original']:+d}。两个独立评估半段的差：{u['halves'][0]:+.6f}、{u['halves'][1]:+.6f}。",'']
 if ar['neutral6']:
  x=ar['neutral6_details']['masked'];z=ar['neutral6_details']['typed6'];lines += [f"只看这些零差：读 t6 和不读 t6 实际改变留用 {x['change']} 次，对后续表现较好/较坏/改判但相同为 {x['better']}/{x['worse']}/{x['tied_change']}。在都看相同八类终局且 t7 完整的条件下，再提供 t6 的过程位，改变 {z['change']} 次，较好/较坏/改判但相同为 {z['better']}/{z['worse']}/{z['tied_change']}。不能将预测数字改变等同于行动改善。"]
 if ar['other']:
  x=ar['other_probe_details']['repeat'];lines+=[f"在模型事前先问另一改法的 {ar['other']} 次里，与同读法恒复试目标比较，主法改变 {x['change']} 次，较好/较坏/改判但平 {x['better']}/{x['worse']}/{x['tied_change']}。这组按事前选择条件化，不代表其他案次。"]
 if ss['n']:
  z=ss['controls'];lines+=['',f"**同意案次（次要，不与争议组混报）**：{ss['n']} 次里另试 {ss['other']} 次；主法相对恒复试 {z['repeat']['difference']:+.6f}，相对付费遮 t6 {z['masked']['difference']:+.6f}，相对普通两次练目标 {z['ordinary_repeat']['difference']:+.6f}。"]
 lines+=['','**可复查的实际改判个案**：以下按固定来源、窗口、轨道、到达号排序，每种效用方向只取第一例，作说明而非效应估计。']
 examples=[]
 for label,ssgn in [('改对',1),('改错',-1),('行动不同但持平',0)]:
  rr0=next((r for r in sorted(ex,key=lambda v:(v['i'],v['w'],v['k'],v['u'])) if r['keep']['active']!=r['keep']['masked'] and np.sign((r['keep']['active']-r['keep']['masked'])*sum(r['halves']))==ssgn),None)
  if rr0 is None:continue
  r=rr0;examples.append(dict(label=label,record=r));lines.append(f"- {label}：来源 {r['i']} / 窗 {r['w']} / {r['k']} / {r['u']}；当时选择{'先试另一改法' if r['asked'] else '再试目标'}，t6差 {r['signed6']:+d}、最终目标实试差 {r['sig7']:+d}；只看 t7 的预测 {r['value']['masked']:+.4f}，把实测 t6 加回来为 {r['value']['active']:+.4f}，最终{'留目标' if r['keep']['active'] else '留原行动'}；32个后续扰动中目标相对原行动的平均差 {sum(r['halves'])/32:+.4f}。")
 lines+=['','范围：这是对既有反馈系统中一个具体决定环节的试验。训练的是选择和解读反馈的数值机制，不是重新训练通用语言模型；候选描述语言和可试行动菜单有限。该实验不能判定隐藏的真实原因，也不证明整个RFL优于RL、SLEEP的独立收益或陌生任务迁移。相同终局、有无过程信息、同读法选不同试验、普通补练须分开比较。','', '[数学说明](MODEL.md) · [事前方案](PROTOCOL.md) · [完整对照、来源分解、预测误差与成本](blind1/audit.json) · [独立练习的权重](fit1/model.json) · [个案](examples.json) · [同分断点](DIAGNOSIS.md)'];(P25/'RESULT.md').write_text('\n'.join(lines)+'\n',encoding='utf8');dump(P25/'examples.json',examples)
if __name__=='__main__':report()
