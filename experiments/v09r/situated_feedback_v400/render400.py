"""Render from reconciled stored receipts, including negative outcomes and disjoint sources; no training/evaluation."""
import json,csv
from pathlib import Path
from collections import Counter
P=Path(__file__).resolve().parent
def j(n):return json.loads((P/n).read_bytes())
A=j('run2/readout/all.json');B=j('family1/readout2/all.json');C=j('receipt1/result.json');D=j('proposal1/readout/all.json');ex=j('run2/exit.json');t=j('run2/practice_end.json');xp=j('run2/portable/execution_replay.json');bb=j('family1/exit.json');dd=j('proposal1/exit.json');M=A['metrics'];N=B['metrics'];R=C['metrics'];Q=D['metrics'];L=[];snap=[]
def line(s=''):L.append(s)
def table(head,rows):
 line('| '+' | '.join(head)+' |');line('| '+' | '.join('---' for a in head)+' |')
 for row in rows:line('| '+' | '.join(map(str,row))+' |')
 line()
def csvout(fname,rows):
 keys=list(dict.fromkeys(k for row in rows for k in row))
 with (P/fname).open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def emp(z):return '{:+}；{} / {}'.format(z['net'],z['help'],z['harm'])
def paths(z):return '{:+}；{} / {}'.format(z['credits'],z['positive_tapes'],z['negative_tapes'])
def dne(z):return '{:+}；{} / {}'.format(z['utility'],z['help'],z['harm'])
def role(M,k,arm,ph='blind'):return M[ph+'/'+k+'/arm/'+arm]
def get(M,k,n):return M['blind/'+k+'/'+n]
def dual(f):return [f(k) for k in 'UT']
line('# V400｜闭环调查、整套实试与实际采纳');line('这是同一热过程模拟器上的机制研究，不是追逐地图、通用任务排行榜或纯 RL 五组重赛。U/T 是沿用的两条相关历史轨道，八个来源分列。一个新局面的多个扰动不作独立训练重复。');line()
line('**效用**：与同根真实参照比，丢掉一个已保住的目标记 −1；未丢且新增所需目标记 +1；其余 0。表中为再相对同一局面原做法的效用差之和，不是得分百分比或成功率。获益/受损数按差的正负数局，终局可能变化而效用不变。');line()
line('**后续定位并修复的执行错误另有新盲测，见 [恒等式修正与第二步的真实价值](IDENTITY.md)、[逐来源结果](identity_by_source.csv)。**');line()
line('## A　从局内真实反应选择第二步');line(f"8 来源 CPU 并行，实练 {ex['online_seconds']/60:.2f} 分钟、{ex['waves']} 波；含启动及后续真实试用、盲测共 {ex['wall_seconds']/60:.2f} 分钟。每来源、每轨的两种学习器均更新 {j('run2/0/last.json')['counts']['U']['rsteps']} 次。8 个来源各自保存在线记忆、训练状态及不用训练框架即可运行的 NumPy 权重。");line()
roles=[('不修正','native'),('等完整练习预算、边练边学','ordinary'),('只准一步，在早期选','early'),('沿用默认早期动作，之后可补一步','one_late'),('同一首步之后不补第二步','first_only'),('同首步，仅看起点和时钟','open'),('同首步，看自己当局的反馈','live'),('读当地默认对照前缀','shadow'),('做对照但遮住结果','mask'),('只在首次可见分歧时决定','firstdiv'),('实跑冻结 V398','old398'),('实跑冻结 V399','old399'),('过程试用后保留的程序','retained'),('最终实试选定的程序','selected')]
table(['实际整套执行','U：净效用；获益/受损','T：净效用；获益/受损'],[[nm,*dual(lambda k:emp(role(M,k,a)))] for nm,a in roles])
line('下表同根直接比较；“不同”是记录的干预决定不同（也可能恰好请求了默认动作），“执行不同”是执行器实际实施的动作序列不同（包含终止时长差）。');line()
table(['左 − 右','U：净差；不同/执行不同','T：净差；不同/执行不同'],[[v,*dual(lambda k:'{net:+}；{actions}/{actual_different}'.format(**get(M,k,'paired/'+v)))] for v in ('live:open','shadow:mask','shadow:first_only','shadow:ordinary','selected:ordinary','last_shadow:initial_shadow')])
table(['物理可达性（后见，不是模型成绩）','U','T'],[[label,*dual(lambda k:get(M,k,'opportunity')[n])] for label,n in [('固定新局面总数','n'),('有改善机会：早步','early'),('有改善机会：晚步','late'),('至少一条单步可改善','best_single'),('允许两步后至少有一条可改善','full'),('所有单步均不能改善而两步可改善','only_two'),('存在特定正交互，即使另有有效单步','specific_interaction')]])
for k in 'UT':
 f=get(M,k,'hypothesis');h=M['practice/'+k+'/practice'];ad=M['practice/'+k+'/admissions'];z=role(M,k,'shadow');obs=get(M,k,'accessed/shadow');line(f"- {k}：{h['investigated_failures']} 次定向调查实际未达到目标的局面。配对组/普通组各 {h['paired']:,}/{h['ordinary']:,} 条完整练习；{h['paired_steps']:,}/{h['ordinary_steps']:,} 环境步。试用 {ad['reviewed']} 个训练块，{ad['adopted']} 次采纳竞争方案。预留分支 {f['n']} 笔：问题实试破坏可加假设 {f['violates_additivity']} 次；重新判断改变是否做预留动作 {f['changed_choice']} 次，净差 {f['net']:+}；预测平方误差（前/后）{f['before_sq']/f['n']:.5f}/{f['after_sq']/f['n']:.5f}。读当地对照前缀在盲测另花 {z['shadow_steps']:,} 步；在只有两步组合能改善的局面命中 {obs['joint_only_hit']} 处。")
line();line('相同盲测局面上重放各训练时长保存的整套程序（均真实部署，未按盲测挑最佳时刻）：')
for name in ['initial','minute_10','minute_20','last']:
 for k in 'UT':snap.append(dict(checkpoint=name,wave=j('run2/0/'+name+'.json')['wave'],history=k,**role(M,k,name+'_shadow')))
table(['快照','波数','U 净差','T 净差'],[[v,j('run2/0/'+v+'.json')['wave'],*dual(lambda k:role(M,k,v+'_shadow')['net'])] for v in ['initial','minute_10','minute_20','last']]);csvout('dose.csv',snap)
line('## B　历史解释能不能在新局面站住？');line('A 的第 0–15 波发现条件规则，第 16–27 波在不重叠的真实历史上估计整套方案后果。八个来源共享一个库（不是八套独立发现）。在新局面先选一种早期请求与三个竞争规则；实测两次、换新扰动再确认一次，只留真实试过的整套方案或原做法。后验只允许看已经发生的结果。每处再在 8 个没用来筛选的未来扰动上运行；报告数是同根配对。');line()
table(['实际保留程序','U：净效用；获益/受损扰动','T：净效用；获益/受损扰动'],[[lab,*dual(lambda k:paths(role(N,k,n)))] for n,lab in [('native','原做法'),('history','按相似历史直接采用'),('fixed_foreign','同样两道固定问题，在另一处试'),('fixed','同样两道固定问题，在接收处试'),('adaptive_before_confirm','自选问题，本地整套确认前的决定'),('adaptive','自选问题并在本地确认后决定'),('random','随机从同一菜单选问题、同样本地确认'),('confirm_only','不利用前两次答案，只用整套确认'),('copy_confirmation','单次确认效用为正才留下')]])
for k in 'UT':
 f=get(N,k,'context');v=get(N,k,'investigate/adaptive');p=get(N,k,'paired/adaptive:history');sq=get(N,k,'paired/adaptive:fixed');cf=get(N,k,'paired/adaptive:adaptive_before_confirm');line(f"- {k}：{f['families']} 个新家族、{f['tapes']} 笔未来；历史判断至少一个方案为正 {f['hist_positive']} 处，实测至少一个方案八次平均为正 {f['useful_family']} 处，至少某次扰动有效 {f['useful_any_shock']} 处。相同规则在同一家族不同扰动上既帮忙又伤害 {f['mixed_sign_rules']}/{f['rules']} 次。自选调查根据先前答案改变第二问 {v['question_reordered']} 处；相对固定提问净差 {sq['credits']:+}。整套再确认改判 {v['changed_at_confirmation']} 处，相对确认前净差 {cf['credits']:+}；最终与照搬历史相比 {p['credits']:+}，按家族均值比较帮助/损害 {p['positive_families']}/{p['negative_families']} 处。")
line();line('## C　同一个“没改善”是哪种物理试验？');line('每处固定调查的两问和一次整套确认，共三笔。之前七个其他来源的练习家族训练校准头。三种读法对同一份真试过的待采用方案重判，先保存决定再与真实未来结果连接；它是离线重判，不是第二轮在线部署。');line()
table(['实试与原做法比','U 笔数 / 效用差为零','T 笔数 / 效用差为零'],[[lab,*dual(lambda k:'{trials}/{zero}'.format(**R[k+'/tested/'+str(n)]))] for n,lab in enumerate(['连请求都相同','请求不同但未改变实际执行','执行不同、公开状态未见分叉','公开状态发生分叉'])])
table(['对同一待采纳方案作判断','U：未来 MSE；净效用','T：未来 MSE；净效用'],[[lab,*dual(lambda k:"{:.5f}；{:+}".format(R[k+'/cal/'+n]['sq']/R[k+'/cal/'+n]['n'],R[k+'/arm/'+n]['utility']))] for n,lab in [('hi','只看历史'),('hf','再读亲自试得的后果'),('rc','再读执行和状态怎样分叉')]])
line('## D　能否让第一笔实试改变模型想试的第二种办法？');line('B 完成后单独登记、全新局面：第一项假说和实际首问完全相同。第二问的收益来自过去的联合试验；只有过去同一根真实执行过两方案才允许将第一份反馈迁移到第二项，不把没试过当作零。窄组仍限相同早期请求；开放组允许改变早期请求；遮住第一份答案只影响第二问选择，随后各组都读回执，并对最终的整个方案另试一次。评估每处六份新扰动。');line()
table(['每组两问+整套确认','U：净效用；获益/受损扰动','T：净效用；获益/受损扰动'],[[n,*dual(lambda k:dne(Q[k+'/arm/'+n]))] for n in ('narrow','wide','deaf','random')])
for k in 'UT':
 v=Q[k+'/opportunity'];w=Q[k+'/arm/wide'];p=Q[k+'/paired/wide:deaf'];a=Q[k+'/paired/wide:narrow'];line(f"- {k}：{v['families']} 处，均可试不同早期动作。事后穷尽候选库的菜单（不是全合法程序空间），至少一项六次平均为正：窄菜单 {v['old_positive']}，扩展菜单 {v['expanded_positive']}。开放组第二问实际换早期动作 {w['new_early']} 次；与暂不读第一份答案相比，第二问变了 {p['different_second']} 次、最后选择变了 {p['different_kept']} 次、净差 {p['utility']:+}；与窄组比净差 {a['utility']:+}。")
line();line('## 资源、口径、失败记录');line()
for ph,v in ex['cost'].items():line(f"- A {ph}：完整操作及参照 {v['runs']+v['reference']:,} 回合、{v['steps']+v['reference_steps']:,} 步；另外局内默认对照前缀 {v['shadow_steps']:,} 步。含研究用测量，不是全都给了学习器。")
for title,g,tim in [('B',B['cost'],bb['wall_seconds']),('D',D['cost'],dd['seconds'])]:line(f"- {title}：{tim/60:.2f} 分钟，完整操作及参照 {g['paths']:,} 回合、{g['steps']:,} 步；另有上游预览 {g['physical_preview_steps']:,} 步。不同方法共用同一实际分支时，物理成本只计一次；每个需调查的接收处三项实验（每项另有真实原做法和参照，共 9 完整回合）。")
line(f"- 便携实现只用 NumPy。在已存盲测中逐帧只给它当时可见的信息，核对 {xp['whole_programs']:,} 次完整程序与 {xp['timely_decisions']:,} 次时刻决策，最终发出的请求与实际运行逐一相符。旧单步控制器仍由原实现实跑；便携包不伪装成旧程序。")
line('- A 首次接线碰到 NumPy 数组日志不能 JSON 序列化；原失败保留，修正序列化后以不同根接线，再正式训练。B 第一版存档读取器误把参考中的 −1 哨兵当作发出的动作；实际语义是发出当时默认请求。改读取器，不重跑环境。C 重判汇总首次有关键词名冲突，只修读数程序，不改锁定取舍。D 的首版读取器误将跨来源的同号局面当作同一根；用完整（来源、局面号）核对，不改原回执。')
line('- 保留旧方法和数据，不把 U/T 或同一接收处的六/八次扰动当独立样本。本轮没有训练 Qwen、没有重跑追逐地图五组，也没有把事后找到的最好动作灌给模型。终局可说明两种动作有不同后果，但不能据此宣称已发现唯一原因。')
rows=[]
for i in range(8):
 am=j(f'run2/readout/{i}.json')['metrics'];bm=j(f'family1/readout2/{i}.json')['metrics'];cm=C['by_source'][str(i)];dm=D['by_source'][str(i)]
 for k in 'UT':
  d=dict(source=i,history=k)
  for name,_ in [(n,None) for _,n in roles]:d['A_'+name]=role(am,k,name)['net']
  for n in ('history','adaptive','fixed','fixed_foreign','random','adaptive_before_confirm','copy_confirmation'):d['B_'+n]=role(bm,k,n)['credits']
  for n in ('hi','hf','rc'):d['C_'+n]=cm[k+'/arm/'+n]['utility']
  for n in ('narrow','wide','deaf','random'):d['D_'+n]=dm[k+'/arm/'+n]['utility']
  rows.append(d)
csvout('by_source.csv',rows)
with (P/'RESULTS.md').open('x',encoding='utf8') as f:f.write('\n'.join(L)+'\n')

