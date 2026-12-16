from pathlib import Path
import json
p=Path(__file__).resolve().parent
def read(n):return json.loads((p/n).read_text(encoding='utf8'))
def ci(x,prec=2):
 return '未测' if x is None else f'{x[0]:+.{prec}f} [{x[1]:+.{prec}f}, {x[2]:+.{prec}f}]'
def show():
 r=read('result.json');s=read('growth_result.json');m=s['models'];a=s['audit'];t=sum(v['minutes'] for v in r['training'].values());mins=s['minutes'];fits=(r['models']['boot_model']['seconds']+m['learned_model']['seconds']+m['extended_model']['seconds'])/60
 lines=['# V447｜加一整轮真实实践，和仅重复优化相比怎样？','', '这是同一个强化反馈学习闭环的延长训练，不是另换任务追分。主实验新盲场运行中、未读取其成绩时写下 LONGER.md。另采一批真实环境经验，然后在另一批原生普通条件中检查。两个盲场不合并、不从中选较好结果。','',f"主线三批真实环境练习 {t+mins:.2f} 分钟（首两批 {t:.2f}，新增 {mins:.2f}）；三段网络拟合另用 {fits:.2f} 分钟。这个数字是按阶段相加的环境练习墙钟时间，机器同时做了部分评估；不是半小时纯梯度更新。备选模型、报告和审计不计入。",f"仅新增练习就有 {s['new_purchases']:,} 份实付试验，来源 {s['new_roots']:,} 个不同有资格的起点。每份包括一项自己按概率选择的条件和独立自然复核，二者合计 {s['paid_pair_steps']:,} 步；另有通常应用、前序历史等，不藏入免费试验。条件顺序：自然／第一处关冷却／第一处开／第二处关／第二处开（每次3步）。偏好次数 {s['preferred']}；加上探索的实选次数 {s['designs']}；首项实试两行动终局非零差 {s['nonzero']:,} 份。",f"新增真实资料 vs 只重放旧资料：28,180 参数，同一个已锁网络出发；两者每轮 {m['extended_model']['updates_per_epoch']} 梯度更新、均实际跑 {m['extended_model']['scheduled_epochs']} 轮。同样 {m['extended_model']['common_validation_roots']:,} 个旧验证起点选轮次并校准。实际所取轮次（新增／只重放）= {m['extended_model']['best_epoch']}/{m['replay_model']['best_epoch']}。只重放者不获取新增环境回执，因此对齐的是优化工作量，不是物理环境成本。",f"独立评估 {s['cases']:,} 个入组案例、{s['roots']:,} 个不同起点，两个分支、两种调查路线；每次先封存最终行动，再在48份不能挑选的通常条件上看行动后果。新增采集与新盲场及主实验相关根重合 {a['shared_roots']}；重新由原始记录读出 {a['field_chronology_and_raw']['ordinary_future_tapes']:,} 份通常应用（非独立科学样本数）。",'','## 结果：新增实际经验相对各对照的差值','根配对均差及95%根自助区间。未来×1000是每千通常应用的净后果差，并非每千次多赢多少；面积从共同源证据后起算，同一384步按已经可以使用的策略计；首达未达截于384。','', '| 路线 | 新实践网络减去 | 未来×1000 | 同384步平均后果差×1000 | 实付步数差 | 首达步数差 | 试法不同／最终不同（好平坏） |','|---|---|---:|---:|---:|---:|---|']
 ln={'prior':'加量前的同一网络','old_replay':'只重放旧资料、同样优化','two_natural':'同读出，两次正常复练','ignore_same_paid':'同样付费但屏蔽第一份读数','natural_only':'仅做一次正常复核'}
 for k in ('反馈','普通补练'):
  for name,lab in ln.items():
   c=s['contrasts'][k+'/new_experience - '+k+'/'+name];v=c['paired'];lines.append(f"| {k} | {lab} | {ci(v['future_x1000'])} | {ci(v['area384_x1000'])} | {ci(v['paid_steps'])} | {ci(v['first_better_capped_steps'])} | {c['different_design']}／{c['different_action']}（{'/'.join(map(str,c['better_equal_worse']))}）|")
 for n,lab in [('new_experience','新增实践'),('prior','加量前'),('old_replay','只重放')]:
  v=s['contrasts']['反馈/'+n+' - 普通补练/'+n]['paired'];lines.append(f"- {lab}模型，反馈路线相对两访普通补练路线：面积差 {ci(v['area384_x1000'])}，未来差 {ci(v['future_x1000'])}（均×1000）。")
 lines+=['','## 回执有没有让模型读得更准？','只在允许申请新试验的访问内，用实际未选的48份普通条件作为预测目标；均方误差×1000（小为好）。不是“找到了真因”的准确率。','', '| 反馈路线使用的模型 | 实选五种条件 | 试前 | 试后 | 自然复验后 |','|---|---|---:|---:|---:|']
 for n,lab in [('prior','加量前'),('new_experience','新增实践'),('old_replay','只重放')]:
  z=s['arms']['反馈/'+n];ms=z['prior_after_trial_after_normal_MSE_x1000'];lines.append(f"| {lab} | {z['designs']} | {ms[0][0]:.3f} | {ms[1][0]:.3f} | {ms[2][0]:.3f} |")
 lines+=['','## 谁能判断什么时候值得多试？（描述性，不用于选模型）','对可选试验，分别在模型事前决定“值得”和“不值得”的来源，看购买和不购买的同案真实对照。只作诊断，不当成随机分组；方向在新根上复查。']
 for ph,lab in [('blind','主盲场'),('long_blind','加量后另一个新盲场')]:
  vv=read('value_'+ph+'.json')
  for who in ('主动选择多试','主动选择不多试'):
   v=vv['反馈/'+who];q=v['realized_extra_vs_only_normal_area128_x1000'];lines.append(f"- {lab}／{who}：{v['visits']:,}次，买与不买的实际后128步平均后果差×1000为 {ci(q)}。")
 lines+=['','原方案 LONGER.md；训练、验证与行动原表 growth_result.json；双方加量模型 extended_model/ 和 replay_model/。两组仍从有限的试法和改法中选，不把会写条件预测、会改主意，等同于一般会归因、会自创假说。']
 with (p/'GROWTH.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
if __name__=='__main__':show()
