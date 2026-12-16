"""Render only sealed actual counts, for handoff. Does not run the simulator or select a method using holdout."""
import csv,json
from pathlib import Path as P
R=P(__file__).resolve().parent
def js(s):return json.loads((R/s).read_text(encoding='utf8'))
def ratio(a,b):return '—' if not b else f'{a/b:.4f}'
def part(d,sec,name):return d[sec][name]
def tbl(header,rows):return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [header,['---']*len(header),*rows])+'\n'
def pos(x):return f'{x:+}'
def write(p,s):
 with (R/p).open('x',encoding='utf8',newline='\n') as f:f.write(s)
A=js('run1/readout/all.json');ad=A['metrics'];B=js('react1/sign_readout_v2/all.json');D=js('signed1/sign_readout_v2/all.json');C=js('orient1/readout/all.json');I=js('run1/feedback_only_readout/all.json');L=js('signed1/learning_readout/all.json');end=js('run1/exit.json');tr=js('run1/practice_end.json');K=('U','T')
out=['# V395｜过程反馈、现场反应和一次方向错误\n','数据单位：U/T 来自同一组 8 个来源的两套相关起始历史，分别报告，不合成独立试验。任务是既有热调度模拟器；效用保全原目标优先，备选比参照多满足本次目标可得 +1，丢失原目标为 −1。净差是逐个同一起点的效用差求和，并不等于新成功局数。所有预测和完整应对表都在相应结果到来之前提交。\n']
out+=['## A｜完整程序：改过的策略仍要亲自实试\n',f"练习 {end['practice_seconds']:.2f} 秒，{end['waves']} 波，包括练习期内反复拟合和比较，不含初始准备及最后的试用与留出评估。可复核执行合计 {A['cost']['episodes']:,} 条完整分支、{A['cost']['steps']:,} 步；上游准备及预览不混进这个数字。同起点同动作共享同一次实际运行；预算统计仍对各方法各自计费。\n"]
rows=[]
labs={'aligned':'带正确配对的过程记录','scrambled':'配错过程记录','terminal':'只预测终局事实','scalar':'只预测效用差','ordinary':'等次数普通补练（也学过程）'}
for k in K:
 for n,lab in labs.items():
  f=ad['forecast'][k+'/'+n];raw=ad['blind'][k+'/'+n+'/shadow'];ret=ad['blind'][k+'/'+n+'/ret'];sel=ad['blind'][k+'/'+n+'/selected'];q=ad['installation'][k+'/'+n]
  rows.append([k,lab,raw['n'],f"{raw['better']}/{raw['worse']}",pos(raw['net']),pos(ret['net']),pos(sel['net']),f"{q['retained']}/{q['tries']}",ratio(f.get('nll',0),f['n']) if 'nll' in f else '—',ratio(f.get('brier_sum',0),f.get('event_entries',0)),f"{f['correct']}/{f['distinguishable']}"])
out.append(tbl(['历史','同等行动权的方法','未见起点','候选胜/负原策略','最新候选净差','练习实留净差','最终试用后净差','练习采纳/尝试','联合终局损失↓','过程 Brier↓','有方向时排对'],rows))
out+=['原策略在各起点作参照，零不意味着不学习；候选、练习中真正留下并服务的策略、以及显式允许回到原策略的最终留用，不能混作同一项。打乱对照与正确配对对照使用相同的事实问题，普通补练可提出不同问题，Brier 不一定可横比。\n','### 模型到底买了什么、改了什么\n']
rows=[]
for k in K:
 for ar in ('D','O'):
  p=ad['paid'][k+'/'+ar];s=ad['service'][k+'/'+ar];h=ad['hypotheses'][k+'/'+('aligned' if ar=='D' else 'ordinary')];rows.append([k,ar,p['n'],p['trigger'],p['actual_different'],p['terminal_tie_with_process_diff'],p['conflict'],p['pivotal'],h.get('born_after_new_feedback',0),s['n'],pos(s['net']),A['cost'][k+'/'+ar+'/query_steps']])
out.append(tbl(['历史','定向D/普通O','配对数','真实失败触发','实测效用不同','同效用而过程不同','两视野最佳预报不同','事实取值可翻转偏好','训练中新问题累计（按源）','普通服务数','服务净差','试验逻辑步'],rows))
out.append('固定网络、所提问题和终局标签不动，只消除新校准记录里真实过程对“更信当前还是更信历史”的差异性信息。此项是离线配对干预：可核对改变了哪些问题/请求，不能冒称另一个策略已长期在线运行。\n')
rows=[]
for k in K:
 n=I['metrics']['next/'+k];f=I['metrics']['blind/'+k];rows.append([k,n['tickets'],n['different_tested_root_pair_question'],n['different_root'],f['n'],f['changed_chosen_question'],f['pair_cases'],f['changed_requests'],f.get('helps',0),f.get('harms',0),f.get('net_observed',0)])
out.append(tbl(['历史','10/20分附近下一波付费试验','改起点/方案对/问题的票数','换掉起点数','留出起点','改变首选问题数','活跃方案对','改变最终请求','有帮助','有害','净差'],rows))
out+=['## B→D｜从同一条轨迹的实际回执作反应\n','B 错把自然延续减备选当作备选优势。左边的 B 值是在旧存档所有动作已实走的情况下按正确符号回算，没有另开任务。D 是发现错误之后单独约定的新任务，对照双方读取相同预测，含失败后亲自试验、试用并保留完整策略。\n']
rows=[]
for tag,m in [('B（事后纠错）',B),('D（新任务）',D)]:
 for k in K:
  s=m['signed'][k+'/live'];t=m['signed'][k+'/fixed_live_minus_open'];rows.append([tag,k,s['n'],s['changed'],f"{s['helps']}/{s['harms']}",pos(s['net']),pos(s['fixed_vs_natural']),pos(s['reversed_vs_natural']),f"{t['changed']}；{t['helps']}/{t['harms']}；{pos(t['net'])}"])
out.append(tbl(['试验','历史','留出起点','修正后改请求','修正胜/负反向','修正−反向','修正−自然','反向−自然','真实反馈 vs 事前平均：改请求；胜/负；净差'],rows))
rows=[]
for k in K:
 for n in ('natural','original','open','live','sampled','end_live','scalar_live','early_direct','reversed_live','selected'):
  z=D['metrics']['blind'][k+'/'+n];rows.append([k,n,z['n'],pos(z['relative_to_original']),pos(z['relative_to_natural']),f"{z['beats_natural']}/{z['worse_than_natural']}",z['best_if_different'],z['available_vs_natural']])
out.append(tbl(['历史','D同权对照','起点','相对原控制器','相对自然后续','胜/负自然','有更好机会时选到最佳','可改机会'],rows))
rows=[]
for k in K:
 h=L['metrics'][k+'/before_after'];c=L['collected'][k];to=D['metrics']['paid'][k];m=D['metrics']['observation'][k];f=D['metrics']['fact_loss'];rows.append([k,c['trials'],to['from_failure'],f"{c['confirmed_better']}/{c['confirmed_worse']}",h['changed'],f"{h['help']}/{h['harm']}",pos(h['net']),ratio(m['top1'],m['n']),ratio(f[k+'/live']['term_nll'],f[k+'/live']['cells'])+'/'+ratio(f[k+'/open']['term_nll'],f[k+'/open']['cells']),ratio(f[k+'/live']['fact_nll'],f[k+'/live']['fact_entries'])+'/'+ratio(f[k+'/open']['fact_nll'],f[k+'/open']['fact_entries'])])
out.append(tbl(['历史','新增配对','其中失败触发','实试胜/负自然','新旧权重同任务不同请求','练习后胜/负练习前','练习后净差','预报12类回执命中','真实/预想 终局NLL↓','真实/预想 过程NLL↓'],rows))
out+=['“练习前”已经有共同的真实历史，绝非从零。两者都使用修正后的效用方向、在同一留出任务读取真实回执；这识别的是加入整套新实践并重估模型的变化，不是单独分离定向挑选或睡眠蒸馏。\n','## C｜为什么要区分“结果不同”和“哪个动作导致哪个结果”\n','同一 10 分钟的真实配对经验；终局头 64 个输出；同等迭代预算。无序头先预测共同参考和两个无序事实，再在实际终局事实不同的配对中学归属方向。条件重放只增加实际不同事实的方向训练权重，不增加环境任务。\n']
rows=[]
for k in K:
 for n in ('flat_joint','flat_conditional','factored_joint','factored_conditional'):
  v=C['metrics'][k+'/'+n];rows.append([k,n,v['cells'],v['facts_differ'],ratio(v['joint_nll'],v['cells']),ratio(v['conditional_nll'],v['facts_differ']),ratio(v['direction_correct'],v['facts_differ']),ratio(v['rank_correct'],v['separable_by_utility']),pos(v['net']),pos(C['metrics'][k+'/'+n+'/selected']['net'])])
out.append(tbl(['历史','头和重放','实测配对','事实不同','联合NLL↓','方向NLL↓','事实归属准确率','效用不同时排对率','候选相对原策略','试用后相对原策略'],rows))
out.append('方向归属、能否区别哪一个事实、选择整套动作和最终效果是不同问题。不能把两份相关历史的例数当独立随机种子做显著性声明。保留 B 所有原结果；B/D 最早一次只读核对器因命名冲突退出，后用 v2 读相同存档成功，没有为了通过核对重跑训练。\n')
write('TABLES.md','\n'.join(out))
rows=[]
for i in range(8):
 am=js('run1/readout/'+str(i)+'.json')['obs'];sc=js('signed1/sign_readout_v2/'+str(i)+'.json');lc=js('signed1/learning_readout/'+str(i)+'.json')['metrics'];ct=js('orient1/readout/'+str(i)+'.json')['metrics'];opt=js('run1/'+str(i)+'/selected_before_holdout.json')
 for k in K:
  bl=am['blind'];g=lambda suf:bl[k+'/aligned/'+suf]['net'];rows.append([i,k,bl[k+'/prior']['n'],g('initial'),g('minute_10'),g('minute_20'),g('frozen'),g('shadow'),g('selected'),opt[k+'/aligned'],bl[k+'/terminal/shadow']['net'],bl[k+'/scrambled/shadow']['net'],bl[k+'/ordinary/shadow']['net'],am['service'][k+'/D']['net'],am['paid'][k+'/D']['n'],sc['signed'][k+'/live']['net'],sc['signed'][k+'/live']['fixed_vs_natural'],sc['signed'][k+'/fixed_live_minus_open']['net'],lc[k+'/before_after']['net'],ct[k+'/factored_conditional:flat_joint']['net']])
with (R/'by_source.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('source history A_blind_n A_initial A_10min A_20min A_frozen A_shadow A_selected A_selection A_terminal A_scrambled A_ordinary A_service_net A_paid D_fixed_minus_reverse D_fixed_minus_natural D_live_minus_open D_post_minus_pre C_factored_cond_minus_flat'.split());w.writerows(rows)
print('Rendered from actual A/B/C/D and independent close-loop readouts')

