from pathlib import Path
import csv,json
p=Path(__file__).resolve().parent
rd=lambda n:json.loads((p/n).read_text(encoding='utf8'))
def ci(v,prec=3):
 if v is None:return '未测'
 return f"{v[0]:+.{prec}f} [{v[1]:+.{prec}f}, {v[2]:+.{prec}f}]"
def main():
 r=rd('result.json');a=rd('audit.json');train=r['training'];bd=r['matched_dose'];com=r['contrasts'];fore=r['forecast'];arms=r['arms']
 lines=['# V447｜反馈能否帮助选择最后一次整套实践','2026-12-09，本地已执行。结论针对当前可控小型调度仿真，不是追逐地图、新通用模型或对原失败的完整因果识别。','','## 这轮学什么','两次普通实试都曾打平。在一条路线中使用V446已靠亲身反馈训练的调查选择器；另一条路线两访都只正常补练。两边都可以提出与验证自己的整套改法。遇到第二访完整比较打平，允许在五种公开条件中选择下一次实践：自然、在第一或第二条候选编辑处改变三步冷却输入（开或关）。原动力学不变，候选、原方案和参照受到完全相同的扰动；训练者不能选择隐藏地图、内部规律或未来成功的轨迹。','新网络先分别预测：如果候选在通常应用较好、持平或较差，在所选条件下会观察到什么过程和整套结果。申请后实跑，再用不由它挑选的独立通常条件做完整复验，才决定留候选还是原行动。没有把压力场中的胜负直接搬回通常环境。之后再用未参与决策的通常回合评估。过程记号从付费练习轨迹聚类学得，后验的方向、如何解读移位试验及如何分配次数从实际经验拟合；硬件旋钮、三步时长、候选程序词表及可用的验证资源是本实验提供的，不声称模型自己发明了这些东西。','','## 真正增加的练习及其对照']
 for key,nm in [('practice','探索'),('trial','主动继续练习')]:
  z=train[key];ct=z['physical_ct'];lines.append(f"- {nm}：{ct['enrolled']:,}个入组案例，{z['rows']:,}份实际购买的整套试验，来自{z['eligible_roots']:,}个有资格的不同起点，{z['minutes']:.2f}分钟。五种设计实际次数 {z['designs']}，每份有另外的自然复验及24次自然应用；同一扰动不充当独立样本。")
 tq=sum(train[k]['minutes'] for k in train);tfit=sum(r['models'][k]['seconds'] for k in ('boot_model','learned_model'))/60
 lines.extend([f"- 主学习器实际采集两批经验 {tq:.2f} 分钟，两个阶段的网络拟合另用 {tfit:.2f} 分钟。没有以等待或盲测冒充训练。28,180个可训练参数，在批次间更新，不是持续修改大模型。",f"- 等量随机继续练习：与主动阶段的 {a['matched_dose']['paired_rows']:,} 份完整场景和行动提案一一配对。一致时复用已付的同一回执 {a['matched_dose']['actually_shared']:,} 份，另有 {a['matched_dose']['new_receipts']:,} 份随机条件真正独立执行；增加 {a['matched_dose']['new_steps']:,} 步，采集 {bd['minutes']:.2f} 分钟。初始网络、训练/留出起点、独立通常复验及24次实际应用完全相同。它是单独的比较组，不能把这些分钟算进主学习器。",f"- 最终一次盲场：{r['cases']:,}案，{r['environment_roots']:,}个不同起点，每条路线 {r['second_visits_per_lane']:,}次回访、每分支48份通常应用。耗时{r['blind_minutes']:.2f}分钟，只算评估。两个环境分支和同案多次来访按根配对处理。",'','## 行动结果：正常复验权、模型读出及计费相同','数值是配对起点均差[95%起点自助区间]，在整个入组访问分母上计算，不仅看被选中或成功的访问。“未来×1000”是外部净后果均差乘1000，不是胜率百分点。面积是从七张共同源票结束起，在相同384步中实际已可部署的行动之平均后果；首达以两份不重叠24次自然回访都优于带入为准，未达按384步，步数越少越好。', '', '| 在反馈路线内：自选条件减对照 | 未来×1000 | 同384步平均后果差×1000 | 实付步数差 | 首达步数差 | 不同最终行动（好／平／差）|','|---|---:|---:|---:|---:|---|'])
 ln={'natural_twice':'两次均自然','random':'随机条件后自然复验','global_fixed':'练习选出的固定强条件','wrong_history':'换绑其他历史来选条件','same_paid_ignore':'同样付费，只用最后自然读数','misread_natural':'把所买条件误当自然来解读','sign_only':'只按实测胜负顺序决定','natural_once':'只做最后一次自然复验','stop':'维持进入新增流程时的判断','boot':'只用首批探索训练的模型','uniform_training':'同等样本量、随机安排继续练习的模型'}
 for k,v in ln.items():
  q=com['feedback/designed - feedback/'+k];t=q['paired'];lines.append(f"| {v} | {ci(t['future_per1000'])} | {ci(t['area384_per1000'])} | {ci(t['all_steps'],2)} | {ci(t['restricted_time'],2)} | {q['changed']}（{'／'.join(map(str,q['better_flat_worse_changed']))}）|")
 for k in ('designed','optional','natural_twice'):
  t=com['feedback/'+k+' - ordinary/'+k]['paired'];lines.append(f"- 反馈路线减两访都普通补练，双方同样使用 {k}：共同384步平均后果差×1000为 {ci(t['area384_per1000'])}；最终为 {ci(t['future_per1000'])}，实付步数差 {ci(t['all_steps'],2)}。")
 lines+=['','## 反馈到底在哪一步产生区别','设计次序：0自然，1/2分别第一处关/开，3/4第二处关/开。']
 for k,nm in [('feedback','反馈'),('ordinary','普通')]:
  z=arms[k+'/designed'];ab=a['selected_condition_real_contrast'][int(k=='ordinary')];v=fore[k+'/designed'];w=r['choice_flows'][k+'/wrong_history'];q=com[k+'/designed - '+k+'/same_paid_ignore'];opp=r['opportunities'][k];lines.append(f"- {nm}路线有{z['eligible']:,}次可设计；实选{z['designs']}。{ab.get('selected_non_natural',0)}次选了非自然条件；与相同底噪的真实自然试验比，{ab.get('public_run_changed',0)}次可见完整轨迹或参照结果不同，{ab.get('paired_process_code_changed',0)}次成对过程类别不同，{ab.get('paired_terminal_delta_changed',0)}次两行动终局差值不同。")
  lines.append(f"- {nm}路线仅把“上一轮意外项和刚才的整套过程”换绑到相同候选/带入/原选择、不同训练起点，{w['different_design']}次改选物理条件，之后仍用正确历史读实际试验，{w['distinct_final_action']}次最终行动不同。另在完全相同的已付试验上屏蔽第一份读数，最终行动有 {q['changed']} 次不同（好平差 {q['better_flat_worse_changed']}）。换绑是负对照，不是给部署者未买的另一场结果。")
  lines.append(f"- {nm}路线：可设计访问中，实际随后两批通常应用都严格支持换掉原选择的有 {opp['later_stable_room']} 次，自选法采纳其中 {opp['designed'][0]} 次；两批都支持维持原选择时，自选法仍错换 {opp['designed'][1]} 次。不能用事后两批结果替学习器选。")
  lines.append(f"- 同一批有资格的访问，预测通常行动差的均方误差减少（×1000，正为改善），相对试前：只见首份过程 {ci(v['MSE_reduction_x1000']['process'])}，见首份过程和终局 {ci(v['MSE_reduction_x1000']['after_first'])}，再见独立自然复验 {ci(v['MSE_reduction_x1000']['after_natural'])}。这是预测指标，不冒充早学会。")
 lines+=['','## 一份具体的已签试验','以下先取盲场第一个分片里满足“选非自然条件”的普通证据，另列最早找到的确实改变终选者；个案不用来估计胜率。']
 used=set()
 for lab in ('0','0_change'):
  q=next((e[lab] for e in a['first_examples'] if lab in e),None)
  if q is None or (q['root'],q['branch']) in used:continue
  used.add((q['root'],q['branch']));pro=q['conditional_prob_of_its_process'];vals=[q[x] for x in ('before_mu','after_mu','after_natural_mu')];lines.append(f"- 起点 {q['root']}，带入{q['entered']}、候选{q['candidate']}，原准备保留{q['old_choice']}。在第{q['when']}步开始{'关' if q['design'] in (1,3) else '开'}三步冷却。模型事前预测，本次后来看到的那类动作/状态过程，如果通常应用是候选较差会有 {pro[0]:.1%} 机会，如果通常候选较好则有 {pro[2]:.1%} 机会（另设持平）。实测试验终局差 {q['read_terminal']:+d}，另一次自然实试差 {q['natural_delta']:+d}；它对通常后果差的预期从 {vals[0]:+.4f} 经 {vals[1]:+.4f} 到 {vals[2]:+.4f}，留下{q['final']}。不是事先知道哪一种解释为真。")
 lines+=['','## 复核入口','原始设计：PROTOCOL.md、MODEL.md、MEASURES.md；等量训练对照的独立预说明：DOSE.md。关键实现：world447.py 的实际试验台与普通输入边界，policy447.py 的联合预测与选条件，collect447.py 与 dose_collect447.py 的亲身试验收集，field447.py 的先签后验与复验。模型分别在 boot_model/、learned_model/、random_model/。','result.json 是统计原表，comparisons.csv 是可直接阅读的对照，audit.json 含逐步回读和事前预测实例。两个训练回合及新盲场根已区分；随机剂量对照与主动阶段的根则是有意一一配对，不冒称独立试验。未更改旧实验、未使用付费资源或安排自动任务。']
 with (p/'RESULTS.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
 with (p/'comparisons.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['comparison','metric','mean','lower95','upper95','different_final_actions'])
  for lab,z in com.items():
   for name,(mu,lo,hi) in z['paired'].items():w.writerow([lab,name,mu,lo,hi,z['changed']])
if __name__=='__main__':main()
