from pathlib import Path
import json,sys
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def dump(out,r,S,B,A,port):
 G=S['groups'];g=G['all'];imp=g['immediate_vs_wait'];cnt=g['choices'];bp=B['groups']['all'];WW=S['waves'];raw=S['raw'];train=B['training'];zp=B['groups']['zero_with_public_change'];ct=sum(s['episodes'] for s in raw.values());ss=sum(s['steps'] for s in raw.values());n=bp['cases'];text=[]
 def pr(s=''):text.append(s)
 def pair(v):return f"{v.get('sum',v.get('net')):+g}（{v['help']}/{v['hurt']}/{v['tie']}）"
 def fmt(v):return f"{v:+.4f}" if v is not None else '—'
 pr('# V401｜反馈是不是帮助模型判断“现在试，还是等等再改”？')
 pr('同一热过程模拟器，8个来源，两条有关联的历史轨道 U/T 分开报告。这不是追逐地图四组／五组的重新排名。数值是实际终局：相对真实参照，丢失已保住的目标记 −1，不丢且新增所需目标记 +1，其余 0。与“不再干预”的差不是成功率。')
 pr();pr('## A. 训练和完整方案的实际尝试')
 pr(f"在线真实交互和更新 {WW['seconds']/60:.2f} 分钟，{WW['waves']} 轮；启动、试用和固定新局盲测另计。各来源各轨三种学习器从同一初始化出发，分别更新 {next(iter(S['stats'].values()))['stats']['steps'][0]} 次，包含相同的80次历史热启动（正式主实验）。完整候选与当时在用的控制器实际竞争 {S['reviewed']} 次，{S['adopted']} 次严格占优而替换；未通过者和不利回合保留。")
 pr(f"逐条审计 {A['panels']} 份原生日志，共 {ct:,} 个完整原生回合、{ss:,} 步；另有付费前缀 {sum(v['prefix_steps'] for v in raw.values()):,} 步，不含上游生成候选的成本。对照以完整回合数配平（并非完全等步），含实际参照：")
 pr('|轨道|配对调查：回合 / 步|普通独立练习：回合 / 步|');pr('|---|---:|---:|')
 for k in 'UT':
  z=raw['practice'];pr(f"|{k}|{z[k+'/paired_credits']:,} / {z[k+'/paired_steps']:,}|{z[k+'/ordinary_credits']:,} / {z[k+'/ordinary_steps']:,}|")
 pr();pr('完整方案从共同首步开始实走；净效用均相对保留该首步、以后普通行动。括号是获益/受损/平局数。')
 pr('|完整方案|U|T|');pr('|---|---:|---:|')
 for tag,label in [('original','沿用原控制器'),('first_only','后续保持普通'),('initial','练习前'),('direct','配对训练、不校正选中偏差'),('calibrated','配对训练、校正选中偏差'),('ordinary','等回合普通练习'),('misbound','新经验跨局错配'),('incumbent','逐块亲自竞争后留下的一整套'),('selected','另外3波试用选定，盲测不再改'),('dose_initial','开始时'),('dose_minute_10','约10分钟'),('dose_minute_20','约20分钟'),('dose_last','练习结束')]:
  if tag in G['U']['whole'] and tag in G['T']['whole']:pr('|'+label+'|'+pair(G['U']['whole'][tag])+'|'+pair(G['T']['whole'][tag])+'|')
 pr();pr('## B. 同一前缀，立即修正 vs 等一拍并保留响应能力')
 pr(f"{cnt['families']} 个盲测局面、每个4个新扰动。比较对象在结果前指定：先验最青睐的一项非默认立即动作，相对一直按普通动作 {fmt(imp['now_minus_close']['mean'])}，相对等一拍再用当前控制器 {fmt(imp['now_minus_wait']['mean'])}。更换参照后有 {cnt['tie_or_sign_change_now_vs_different_reference']} 局的正/零/负号不同（严格变号 {cnt['strict_wait_changes_sign_for_prenominated_now']} 局）。")
 pr(f"等一拍的 {cnt['suffixes']} 次未来实跑中，后续确实提出非默认请求 {cnt['wait_reacts_suffixes']} 次，相对从此普通，实际执行轨迹不同 {cnt['wait_phys_diff_suffixes']} 次。等一拍平均相对普通为 {fmt(imp['wait_minus_close']['mean'])}。交换另一后缀后来选择的时刻与动作再实跑：{cnt['swapped_trials']} 笔中脚本不同 {cnt['swapped_script_distinct']}、路径确实不同 {cnt['swapped_paths_differ']}；本局响应减错配脚本的均值 {fmt(imp['direct_per_suffix_yoke']['mean'])}。相同脚本不能算两次不同的应变。")
 pr(f"被提名的整项，在另一次确认后预报 {fmt(g['nominee']['forecast_after'])}，未来实际相对普通 {fmt(g['nominee']['actual_nominee'])}。事前问题并非总选立即收益最大的动作：{cnt['question_not_immediate_favorite']}/{cnt['families']} 次问了另一项；{cnt['nonzero_information_rank_spread']} 次三项问题的信息价值不全相同。")
 pr('|粗反馈解读器相对哪种方法|可匹配局面|最后选择不同|U 净差|T 净差|平均效用差|');pr('|---|---:|---:|---:|---:|---:|')
 for arm,label in [('unread','照样付费但不读本次结果'),('history','只用历史响应模式做贝叶斯更新'),('random','第一道问题随机，其余相同'),('first_only_read','读第一问，但不让确认改变决定'),('foreign','读另一匹配局的第一问，本局确认'),('copy','直接照本次正负号留或弃'),('always_close','之后一直普通'),('always_wait','等一拍后还可以反应')]:
  z=g['adaptive_minus'][arm];pr(f"|{label}|{z['n']}|{z['different']}|{G['U']['adaptive_minus'][arm]['sum']:+g}|{G['T']['adaptive_minus'][arm]['sum']:+g}|{fmt(z['mean'])}|")
 pr();pr('## C. 过程反馈有没有补上“终局没差但事情发生了变化”？')
 pr(f"开发期前8波384次问题中，349次终局效用差为零，其中306次实际可见状态不同。因此补充三网同批次实验。副实验正式采集时为避免与主实验争用内存，等主实验退出，每次最多并行3个独立来源；并未缩减8个来源或每局的实验次数。只用主实验练习的 {train['family_count']:,} 个局面，{train['panel_count']} 个来源面板，每网 {train['counts']['process']['parameters']:,} 参数，{train['steps_each']} 次相同批次更新。预测效用差、实际执行是否分叉和时长差；不提供正确动作标签。新的范围与新权重另存，未根据其新局结果选模型。")
 pr(f"另外实测 {n} 个新局面（共安排 {sum(B['cost'].get(k+'/scheduled',0) for k in 'UT')}，达不到观测前缀者未填零）。每种方法逻辑上买两组三次运行：左右方案和真实参照。同请求实际共用、不同方案独立实际执行。锁定答复后换四个扰动。总实际 {B['cost']['episodes']:,} 整局、{B['cost']['steps']:,} 步；计费前缀另 {B['cost']['prefix_steps']:,} 步。")
 pr('|所读内容|新局数|相对之后一直普通：U/T平均|第一问后，效用预测误差 MSE|执行分叉预测误差 Brier|时长误差 MSE|确认改变决定|每局两次诊断实际逻辑步数|');pr('|---|---:|---:|---:|---:|---:|---:|---:|')
 for nm,lab in [('process','过程与粗回执'),('coarse','只看效用差/执行是否、何时分叉'),('unread','不读本局答案'),('foreign','同一个过程网，但读他局路径，粗回执相同')]:
  m=bp['methods'][nm];u=B['groups']['U']['methods'][nm];v=B['groups']['T']['methods'][nm]
  if m['n']:pr(f"|{lab}|{m['n']}|{fmt(u.get('average_gain'))}/{fmt(v.get('average_gain'))}|{m['proposed_utility_mse']:.5f}|{m['proposed_divergence_brier']:.5f}|{m['proposed_duration_mse']:.5f}|{m['confirm_changed']}|{m['mean_logical_diag_steps']:.1f}|")
 pr('|同局配对：过程组减对照|分母|不同提名|不同最终行动|获益/受损/平局|平均差|');pr('|---|---:|---:|---:|---:|---:|')
 for nm in ['coarse','unread','foreign']:
  m=bp['process_minus'][nm]
  if m['n']:pr(f"|{nm}|{m['n']}|{m['nom_changed']}|{m['changed']}|{m['help']}/{m['hurt']}/{m['tie']}|{fmt(m['mean_gain'])}|")
 if zp['cases']:
  v=zp['process_minus']['coarse'];pr(f"在首问粗效用相等、公开状态仍有不同的 {zp['cases']} 个新局面，过程组相对粗反馈组 {v['help']} 好/{v['hurt']} 差/{v['tie']} 平，平均 {fmt(v['mean_gain'])}。这是诊断切片，不是新总体。")
 K=j(P/'kernel_result.json');sg=j(P/'signal_result.json');kb=K['group']['all'];ko=kb['original'];kc=kb['one_real_family']
 pr();pr('## D. 一份经历是否无意中被当成许多份证据？')
 pr(f"检索库按局面去重了，但旧噪声表没有做到同一件事：同一个当地默认动作也是 CLOSE，其后果被算了两遍；每局的多组比较与对称翻转合计计入60个单位。它们不是60份独立经验。另写的估计器去掉等价方案，将同局所有成对后果合组成总质量1。原始终局和主实验权重未改。")
 pr(f"在 {K['families']} 个练习局面拟合，再在主实验新局的已实跑分支上读取。固定同一个问题检验未来后果，原/新多类 Brier 误差 {ko['multiclass_brier']:.5f}/{kc['multiclass_brier']:.5f}，对数损失 {ko['log_loss']:.5f}/{kc['log_loss']:.5f}（低为好）。让原历史推理器使用新表，最终行动变 {kc['changed_choice']}/{kc['n']} 个，平均效用差 {kc['gain_vs_original']:+.5f}。这是已有真实分支的事后算法重放，不是新跑了一批局或重训了整网。")
 pr('|轨道|练习学得：这一试结果相对原预测的线性权重|固定盲测问题：原预测误差|直接照搬第一次结果|按练习学得权重使用|同一问题四个新后缀实际效果不一致的局面|');pr('|---|---:|---:|---:|---:|---:|')
 for kk,zz in sg.items():pr(f"|{kk}|{zz['alpha']:.3f}|{zz['mse_prior']:.5f}|{zz['mse_copy_current_trial']:.5f}|{zz['mse_practice_weight']:.5f}|{zz['outcome_varies_across_repeats']}/{zz['blind_n']}|")
 F=j(P/'factor_result.json');fg=F['groups']['all'];pr();pr('## E. 补测：失败究竟更像是首步、后一步，还是两者的组合？')
 pr('主实验640个完整盲测局面上，新首步与原有公开规则相比，在后面都按普通动作时，U/T 净效用分别 −17/−22。表中 native 的首步实际来自既有公开规则，并非“从头到尾没用算法”或纯 RL。这个发现出现在结果之后；下面另取从未用于训练、试用、主盲测或过程盲测的实跑局面，不把已知结果冒充新证据。')
 pr(f"共 {fg['n']} 个新局面、每局四个完整组合及一条原参照（共 {F['cost']['episodes']} 局、{F['cost']['steps']:,} 步）。早步两种做法 × 后段普通/同一个经竞争保留的控制器，控制器在各自实际看到的状态上实时响应。")
 pr('|同局可复核的效用差|U：净值（好/坏/平）|T：净值（好/坏/平）|');pr('|---|---:|---:|')
 for field,lab in [('early_if_ordinary','只换新首步，后段普通'),('early_if_reactive','只换新首步，后段均可反应'),('late_if_public','保留原首步，加入后段反应'),('late_if_learnt','保留新首步，加入后段反应'),('interaction','两因素的交互差'),('net','两处都改变 vs 两处均保留原做法')]:
  pr(f"|{lab}|{pair(F['groups']['U'][field])}|{pair(F['groups']['T'][field])}|")
 pr(f"有 {fg['nonzero_interaction']} 个局面的组合效果不能用单独效果直接相加。例：来源0、T、根12107100033：四项效用依次为原首步/普通0、只换首步0、只开后段0、两者同时−1。只有新首步进入的状态触发了后段改请求；三条单独/对照路线保住的目标，在组合路线丢失。不能把每次失败都判给最后一个动作。")
 pr();pr('## 怎么复核、怎么用，哪些话不能说')
 pr(f"独立 NumPy 推理接口重放了 {port['action_replayed']:,} 次完整方案的动作；{port['adaptive_matched']} 个主实验问题的提名与采纳、三个过程解读对照各 {port['path_process']} 个新问题，都与实跑存证一致。可从 [部署用法](USAGE.md) 开始。")
 pr('主结果有 [按来源配对明细](analysis401/by_source.csv)、[完整方案与时长剂量](analysis401/whole_by_source.csv)、[机器可读分析](analysis401/findings.json) 和 [额外过程实验](path_result.json)。试运行时有过一次解析错误，未运行任何环境；首次独立部署重放有过观测类型错误，两份日志与首次失败产物均保留，修正后才报告可用。')
 pr('这是真实模拟器中的行动与反应，不是现实部署。能从同一前缀重新抽取未来扰动是重要假设；每个局面的四个后缀不是四次独立训练。某个反应能预测后果，不表示已找到失败的唯一原因。新头被完整实试、有些被留下，与证明对未知任务长期有效不是一回事。跨局错配和普通练习对照让原因可查，不把一个局部正值当作完整强化反馈学习已经解决。')
 out.write_text('\n'.join(text)+'\n',encoding='utf8')
if __name__=='__main__':
 r=P/'run1';dump(P/'RESULTS.md',r,j(P/'analysis401/findings.json'),j(P/'path_result.json'),j(P/'full_audit1/audit.json'),j(P/'portable/replay.json'))
