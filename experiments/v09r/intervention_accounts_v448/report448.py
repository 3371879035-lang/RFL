from world448 import *
from pathlib import Path
import csv
CAT=['两边均已结束','只有对照尚未结束','只有改动程序尚未结束','该公开量较低','两边相同','该公开量较高']
CHAN=['时钟','热量','进气条件','当前作业到截止期余量(有截断)','当前作业剩余量','已就绪作业数','就绪作业的总剩余工作量','距离下一项作业释放的步数','及时/完好状态标记']
def cm(v,n=3):
 if v is None:return '不适用'
 return f'{v[0]:+.{n}f} [{v[1]:+.{n}f},{v[2]:+.{n}f}]'
def feature_name(n):
 if n.startswith('process_residual_'):return '实测“'+CAT[int(n.rsplit('_',1)[1])]+'”指示值减其试前概率'
 if n.startswith('end_residual_'):return '实测终局差符号为'+n[len('end_residual_'):]+'的指示值减其试前概率'
 if n.startswith('action_opinion_change_'):return '实试后对整套程序'+n.rsplit('_',1)[1]+'的预期后果变化'
 return {'joint_surprise':'联合读数的意外程度','process_surprise':'过程读数的意外程度','end_surprise':'终局读数的意外程度','belief_motion':'模式权重重新分配的幅度','gap_of_competing_accounts':'该实试对两种领先模式的对数似然比'}[n]
def main():
 r=rd(ROOT/'result.json');au=rd(ROOT/'audit.json');G=r['gate'];N=r['amendment'];T=r['phases'];z=r['info'];f=r['fit'];A=r['arms'];C=r['contrasts'];p=T['field'];g=au['counts']['field'];new=r['readers'];l=['# V448｜从实际失败提出可做实验的解释，实践决定是否修改解释库','2026-12-09，本地原生两类调度仿真，未运行旧版研究或更换奖励。','', '## 实际完成的闭环','从同一普通补练后的未解决失败出发，模型先用历史上重复实施的单行动改动学习过程模式（不以分数给模式命名）；从当下支持的模式里，找出会建议不同整套行动的两个。对只差一个行动开关的两套方案，它事前写明要看哪个时点的哪项公开状态，以及各解释预计会看到什么。只让它买一个试验；据实际读数更新，再独立运行最终提名与原方案三个普通回合，实测合计为正才改变行动。多种原因可共存，这里的模式权重不是失败责任份额。','', '另把一处未买的单步改动留给检验：在原决定封存后实跑四个独立通常扰动，看刚才的经验能不能预报这处改动的过程。每次的同扰动反事实是实跑两套程序，不是模型想象。训练用另外24份正常应用；盲场48份，不向本案选择者透露。','', '## 训练量与独立核对','| 批次 | 不同适用起点 | 适用分支访问 | 环境采集分钟 |','|---|---:|---:|---:|']
 for key,lab in [('discover','发现阶段：8份实际四程序析因实试'),('active_a','主动实践A：自己选一次、再用独立实践验证'),('active_b','主动实践B：含旧解释和自提修订的真实完整验证'),('field','全新盲场（不计训练）')]:
  e=T[key];l.append(f"| {lab} | {e['roots']:,} | {e['rows']:,} | {e['minutes']:.2f} |")
 total=sum(T[k]['minutes'] for k in ('discover','active_a','active_b'));times=sum(v['seconds'] for v in f.values())/60;l.extend([f"三批采集共 {total:.2f} 分钟，三次主网络拟合另用 {times:.2f} 分钟；学习例外节点 {N['seconds']/60:.2f} 分钟、分辨率对照训练 {new['seconds']/60:.2f} 分钟另列，盲测和读回不冒充训练。主网络 {f['basis']['parameters']:,} 参数，批间实际更新，批内根据回执即时更新决策状态。发现阶段的16模式在未参与拟合的同案两半实试中，同属一个模式的比例 {f['basis']['dictionary']['valid_split_match']:.1%}，按各自边际独立匹配会有 {f['basis']['dictionary']['valid_independent_match']:.1%}。这不是16种真实原因的识别率。",f"现场 {p['counts']['arrivals']:,}个到达，{p['counts']['failed']:,}次原失败，{p['counts']['enrolled']:,}个满足前两次平局并入组的案例、{r['cases']:,}个末次仍可调查的分支访问；主要比较在这 {r['roots']:,} 个独立起点上配对。旧模型和所有新方法共享实际可行动起点。独立来源审查无训练/盲场起点交叉。",'','## 过程目标和实践目标分开看','Brier为多类别过程预测误差，正的“误差减少”代表读到反馈后比自己试前更准；不是给原因打了正确标签。每个保留试验的所有可观测时点和通道都计入，不只挑模型说中的。×1000是放大显示，不是胜率。未来后果来自未挑选的通常应用。同256步从共同补练完毕的时刻算起，按实付诊断及整套验证时间扣除部署延迟，是可用行动的平均外部后果，不是训练期间累计领取的奖励。不同训练成本另列；区间是3000次配对起点自助的探索性95%区间。','', '| 当前自选方案 减 对照 | 保留干预Brier优势×1000 | 后续自然后果差×1000 | 同256步后果差×1000 | 步费差 | 提名不同／最终不同 |','|---|---:|---:|---:|---:|---:|'])
 labels={'ordinary':'正常比较当前最有希望的两套程序，同一读出和验证权','random':'随机合法干预与观察坐标，同一读出','terminal':'同一试验只读终局符号','masked':'同一试验完全屏蔽结果','misbound':'同一读数但错接历史模式','direct':'不买诊断，直接通常验证','basis':'只用最初发现批学的模型','previous_round':'少一批自选实践的模型','legacy447':'原V447普通路线的两次自然复验','legacy_sign':'原整套两次实测只按胜负符号'}
 for key,lab in labels.items():
  q=C['self - '+key];v=q['paired'];l.append(f"| {lab} | {cm(v.get('xBrier'))} | {cm(v['future_x1000'])} | {cm(v['area256_x1000'])} | {cm(v['steps'],2)} | {q['changed_nominee']}/{q['changed_final']} |")
 l+=['',f"自选方案的试前 → 试后 Brier 误差减少×1000：{cm(A['self']['xBrier_gain'])}。自选试验中 {z['rival']:,} 次两解释对于行动意见不同，{z['modal_predictions_disagree']:,} 次它们预报的最可能过程类别也不同。真实读数使两者相对排序反转 {z['posterior_pair_reversals']:,} 次。真实只动一处的提问 {g.get('self_one_action',0):,} 次，其中 {g.get('self_actual_requested_action_diverged',0):,} 次确实在指定步提交了不同动作；{g.get('self_measured_state_changed_both_alive',0):,} 次双方仍运行并在指定公开量上实际不同。其余包括未触发、未走到或即使触发也没改变指定读数，不划成成功。",f"自选实试后提名不同于带入 {A['self']['nominate_alternative']:,} 次，经三份真正通常试验最终采用 {A['self']['changed_action']:,} 次；其中48份未来上更好/一样/更差 {A['self']['accepted_outcome_counts']}。普通补练对应 {A['ordinary']['nominate_alternative']:,}/{A['ordinary']['changed_action']:,}，分别为 {A['ordinary']['accepted_outcome_counts']}。"]
 for key,lab in [('same_edit_other_background','同一处改动换另一处的背景'),('earlier_edit_to_later','看较早改动结果去预报较晚改动'),('later_edit_to_earlier','看较晚试验去预报另一回合的早期改动')]:
  h=A['self']['transfer'][key];l.append(f"- {lab}：{h['n']:,} 次，过程Brier改善×1000 {cm(h['gain'])}。后者是关于共同情境的证据，不是晚发生的事情导致早先发生的事。")
 l+=['','## 模型提出的新修订有没有留下','候选条件、阈值、修订哪一项干预预测、各整套行动的纠正量均从A批亲历的预测误差中学习。B批先让父本和修订看到同一份真实读数，分别提名并真实检验整个方案，再按B批事先约定的规则决定是否采用。']
 _,q,idx,cat,prev,fact=N['largest_observable_residual'];slot,lag,c=desc(idx);l.extend([f"学习出的条件：{feature_name(N['name'])} {'>' if N['right'] else '≤'} {N['threshold']:.4f}（A批 {N['condition_count']:,}/{N['n']:,} 次）。A批该条件内一项较明显的误差：比较程序 {P[q]} 后在第{slot+1}处编辑时点再过{lag}步的「{CHAN[c]}」，对于“{CAT[cat]}”原预测 {prev:.1%}，实测 {fact:.1%}。这是从A发现的异常，不拿它作为B或新盲场的验证结论。",f"B批真实验证：条件触发 {G['fired']:,} 次，父子提出不同整套改法 {G['distinct_practiced_nominees']:,} 次；完整试后去留有 {G['distinct_retained']:,} 次不同。未见干预Brier减少×1000 {1000*G['brier_reduction']:+.3f}，同256步行动后果差×1000 {1000*G['area256_difference']:+.3f}。**按预定规则实际{'采用修订' if G['adopted'] else '不采用修订，保留父本'}**。不是人工挑盲场好结果上位。"])
 v=C['proposed_account - parent_account'];l.append(f"另一个全新盲场仍记录候选而不改决定：候选减父本保留干预Brier优势×1000 {cm(v['paired']['xBrier'])}，同256步后果差×1000 {cm(v['paired']['area256_x1000'])}，正常未来差×1000 {cm(v['paired']['future_x1000'])}。")
 l+=['','## 是试验没有信息，还是表示损失信息？']
 v=C['rich_self - sparse_self'];l.append(f"这两组拿同一试验、同一数据与初值、同结构与预算；一组读实际整段公开轨迹，另一组只收到承诺的稀疏读数和终局符号。完整减稀疏的跨干预Brier优势×1000 {cm(v['paired']['xBrier'])}，同256步外部后果差×1000 {cm(v['paired']['area256_x1000'])}，正常未来差×1000 {cm(v['paired']['future_x1000'])}。试前无权知道这段轨迹，读得更准也不能省略整套验证；没测出优势不等于信息论上没有信息。")
 l+=['','## 预先作出不同断言，实试后再读（按原现场顺序取例）']
 used=set()
 for tag in ('first_testable','belief_flip','final_help','final_hurt'):
  if tag not in r['examples']:continue
  x=r['examples'][tag];key=(x['rt'],x['br'])
  if key in used:continue
  used.add(key);pr=x['claimed_process'];cat=x['cat'];slot,lag,ch=x['observe'];tm,act0,act1=x['edit'][1][slot]
  l.append(f"- 起点 {x['rt']}、分支{x['br']}。对比整套程序{x['edit'][0]}，关注第{tm}步源命令{act0}换成{act1}后再过{lag}步的「{CHAN[ch]}」。两种记忆模式{x['modes']}分别建议行动{x['recommendations']}。后来真实看到“{CAT[cat]}”，其试前概率分别 {pr[0][cat]:.1%}/{pr[1][cat]:.1%}；实试还观察到整套终局差符号{x['end_sign']:+d}。两模式的相对赔率 {x['previous_odds']:.3f} → {x['new_odds']:.3f}。带入{x['before']}、提名{x['nom']}、实际通常复核后留下{x['retained']}；同样买但屏蔽回执留下{x['masked_retained']}。这是有界环境中的可反驳解释实例，不是真实唯一原因。")
 l+=['','## 文件','原始决策：PROTOCOL.md、MODEL.md、READER.md、REVISION.md。主结果 result.json、comparisons.csv；自提例外原文 amendment/lock.json，真实采用决定 adoption.json；全量本阶段存储回读 audit.json。独立现场不是跨任务推广；两处可改时点、干预接口、公开坐标及整套复验规则是现阶段的实验支架，未实现从开放世界自行发明原因或试验权限。']
 with (ROOT/'RESULTS.md').open('x',encoding='utf8') as f0:f0.write('\n'.join(l)+'\n')
 with (ROOT/'comparisons.csv').open('x',encoding='utf-8-sig',newline='') as f0:
  cw=csv.writer(f0);cw.writerow(['comparison','metric','estimate','low95','high95','different_nominees','different_final'])
  for nm,co in C.items():
   for k,v in co['paired'].items():cw.writerow([nm,k,*v,co['changed_nominee'],co['changed_final']])
if __name__=='__main__':main()

