"""Render from completed measured outputs; no training, no simulator."""
from pathlib import Path
import sys,gzip,json,hashlib
P=Path(__file__).resolve().parent
def j(s):return json.loads((P/s).read_bytes())
def paired(a):return sum(x>0 for x in a),sum(x<0 for x in a),sum(x==0 for x in a)
def main():
 D=j('score1/result.json');B=j('bench1/result.json');C=j('comp_baudit/evidence.json');CT=j('comp_taudit/evidence.json');G=j('comp_gap2/result.json')['all'];E=j('score1/examples.json');A=D['audit'];ag=D['aggregate'];v=ag['role']['verified'];N=ag['n'];s0,s1=v['stage'];u=ag['adaptation']['data'];cs=C['n'];M=C['multiple']['n'];f=C['all']['roles']['factual'];f2=C['multiple']['roles']['factual'];evidence=[json.loads(l) for l in gzip.open(P/'comp_baudit/cases.jsonl.gz','rt',encoding='utf8')];res=[];put=res.append
 put('# V403｜让历史给出可推翻的预期，让行动决定改法')
 put('热过程调度模拟器，8 个来源，每来源 U、T 两条相关的经历线。问题是：模型能否在失败后提出具体预期，接受反例，主动改变下一次实践，最后把经整套实试的改法用起来？预测和终局分数用来检验这些步骤，不单独定义强化反馈学习。沿用原可行动策略和强标量读法，不是追逐地图数个从零训练组的重赛。')
 put('## 1. 实际练习和可见信息')
 a=A['stats'];n=A['native']['practice'];put(f"累计 {A['waves']} 轮，训练计时 {A['seconds']:.1f} 秒（{A['seconds']/60:.2f} 分钟；不含初始化、选法与盲测），采集主程序用时 {A['wall']:.1f} 秒。练习期有 {a['practice']['ordinary']:,} 次普通任务，其中 {a['practice']['failure']:,} 次真实失败；{n['episodes']:,} 回合/{n['steps']:,} 环境步包括调查、教学补全、对照和参照，不能当作独立样本。候选初始策略经独立普通任务比较，{A['admissions']['review']} 次比较中 {A['admissions']['adopt']} 次替换下一轮实际采用的默认。选法期 {a['trial']['ordinary']} 个普通任务；另有 {a['blind']['ordinary']} 个盲测普通任务，其中 {N} 次失败进入调查、{a['blind']['success']} 次成功不调用诊断。")
 put('每次失败先检验两个预先给出的局部预测，再以新扰动将提名整套与原整套配对试一遍，之后锁定。所有调查组支出相同次数（每组 6 个行动回合加 3 个参照回合，行动长度可不同）；锁定后测另外 4 个扰动。海量训练补全数据另计，不是部署时免费或实时可见的数据。训练时筛查前缀所用的旧模块与预演也有成本，另见 audit1/audit.json 的 upstream 字段。')
 put('## 2. 模型有没有听取反馈，第二次做了什么')
 sup=s0['support'];put(f"第一问是“换成方案 j，指定时刻的指定公共量会不会往某一方向变”，而非泛问是否不同。首个实试支持 {sup.get('supported',0)}、实际反向 {sup.get('opposite',0)}、不变 {sup.get('no_change',0)}、无共同观测 {sup.get('not_observed',0)}；不把后两类改写成支持。与能自行选第二问的仅终局对照相比，第二问（方案、时间/变量或方向）在 {u['second_claim_diff_vs_scalars']}/{N} 局不同，测试方案在 {u['second_scheme_diff_vs_scalars']} 局不同，实际试跑的公共轨迹在 {u['second_physical_diff_vs_scalars']} 局不同。与收到第一回执之前暂定的第二问相比，{u['second_claim_diff_vs_pre_first']} 局改变；不只是换措辞。")
 put('第一问收到回执后，预测另外四次独立扰动。Brier 越小越好；二类检验所预测方向，四类还区分升/降/不变/未观察到。每个失败根等权，不把四次读数当四个独立学习者。')
 put('| 同一题目的预测方式 | 方向 Brier | 四类 Brier |\n|---|---:|---:|')
 for name,role in [('行动前的共同预期','prior'),('当前亲自测到的状态＋历史','verified'),('同题同终局反馈、遮蔽当前局部事实','same_scalar'),('历史别局的匹配事实（无匹配则遮蔽）','other_history')]:
  vals=s0['before'] if role=='prior' else ag['role'][role]['stage'][0]['after'];put(f'| {name} | {vals[0]:.5f} | {vals[1]:.5f} |')
 for key,title in [('copy_once','直接照搬最近一次局部读数（新预测基线）'),('count_with_fact','按可见条件和当前实测查经验频数'),('count_scalar','同经验频数、不看当前局部读数')]:
  _,b,c=B['stages']['0'][key];put(f'| {title} | {b:.5f} | {c:.5f} |')
 put(f"匹配别局事实的首题覆盖 {ag['donors']['covered']}/{N}，其中 {ag['donors']['different']} 次与当次事实不同。用于预测能力对比的查表项按来源/线别分开，仅用训练的 {B['practice_roots']:,} 个实际失败根；每根每题型算一次，分层退避不重复计数。它与照搬读数都是离线预测对照，没有替其运行整套行为策略。各来源见 score1/source.csv 和 bench1/source_track.csv。")
 put('## 3. 最后留下的行动：不要把判断变化说成终局获益')
 put('| 方案 | 四次新扰动平均效用相对原方案 | 与完整反馈相比：完整反馈较好 / 较差 / 相同（根数） |\n|---|---:|---|')
 for key,title in [('verified','完整反馈'),('same_scalar','同问题同终局、遮蔽局部事实'),('solo_scalar','仅终局、自选两次调查'),('random_practice','随机补充两次练习、看终局'),('process_only','优先可复现状态、不考虑任务关联'),('no_final_receipt','整套照样实试、遮蔽整套确认结果')]:
  y=ag['role'][key]['value'];val,hi,lo,tie=ag['compare'][key]['terminal_gain'];put(f'| {title} | {y:+.5f} | {hi} / {lo} / {tie} |')
 put(f"同题遮蔽局部事实时，最终留下的方案有 {ag['role']['same_scalar']['kept_differs_from_main']}/{N} 局不同，在四个扰动上合计 {ag['role']['same_scalar']['actual_differs_from_main']} 条最终实跑轨迹不同。完整路径的最后整套回执改变原定去留 {v['last_receipt_changed']} 次。终局效用是相对同场参照：丢原有目标记 −1；原有目标都保留且新增所查目标记 +1；其余 0。表中是该效用对在用默认方案的差，不是成功率。")
 put('同一批盲测普通任务，以不同训练时刻的默认快照直接运行（普通任务成功率；不是调查后分数）：'+ '，'.join(f"{nm} {D['normal'][k][1]:.2%}" for k,nm in [('dose_initial','起始'),('dose_min10','约10分钟'),('dose_min20','约20分钟'),('dose_last','末次')] if k in D['normal'])+'。这些是在同一观察窗内的读数，不判定模型已饱和。')
 if 'opposite_then_changed' in E:
  z=E['opposite_then_changed'];x,y=z['verified_steps'];ys=z['only_scalar_steps'][1];var={1:'温度',3:'任务余裕',4:'当前任务余量',5:'就绪任务数',6:'就绪总工作量'};sg={1:'更低',3:'更高'}
  put(f"**一个真实反例**：来源 {z['i']}/{z['k']}，根 {z['root']}。第一次预测方案槽 {x['j']} 在时刻 {x['tick']} 使{var[x['sensor']]}{sg[x['s']]}，实测方向相反；模型随后测试槽 {y['j']} 在时刻 {y['tick']} 的{var[y['sensor']]}。仅看终局、自选第二问的模型测试槽 {ys['j']}。两者最终留用槽 {z['keep']['verified']} / {z['keep']['solo_scalar']}，新扰动效用差分别为 {z['gain']['verified']:+.2f}/{z['gain']['solo_scalar']:+.2f}；槽 0 表示留原整套。")
 put('## 4. 一个局部原因是否经得起直接动手检验')
 put(f"新定位模块用另一批 {CT['n']['normal']} 个普通任务；对每个来源，只用其余七来源训练该模块。冻结上游约 10 分钟的快照，在另外 {cs['normal']} 个普通任务上盲测：{cs['failure']} 次失败，{cs['eligible']} 次在预测时刻前确有两个方案请求不同的动作，{cs['failure']-cs['eligible']} 次没有这类可动手查的候选；后者不是证明没有原因。在 {M} 局有多个动作均可能解释结果。首次看实试后有 {cs['sign_switched']} 个可调查案例更换了要验证的方向。")
 put('不是把改整套后出现的差异直接归给一个动作：模型挑实际不同的一步，既将该动作插入原方案，也将它从替代方案撤回；其余步骤仍由各自原策略根据新产生的历史执行。用另一扰动配对比较原、替代、插入、撤回四个完整程序。三个变化都按预期发生才记“联合支持”。以下按每根四个新扰动的比例再等权平均；不等于找出了原来失败的唯一或全部原因。')
 put('| 早期动作选择方法 | 所有可查根的联合支持率 | 多候选根的联合支持率 |\n|---|---:|---:|')
 for id,nm in [('factual','学习选择'),('structural','只用动作和时序等结构特征'),('first','总选最早差异'),('last','总选最晚差异'),('uniform_expectation','所有候选精确均匀平均')]:
  put(f"| {nm} | {C['all']['roles'][id]['metrics'][0]:.2%} | {C['multiple']['roles'][id]['metrics'][0]:.2%} |")
 d=G['counts'];gm=G['metrics'];put(f"多候选的 {M} 局中，有 {M-d['model_not_first']} 局学习选择仍是最早一步。真正把整套改法留用后，{cs['eligible']} 局中有 {f['surgery_kept']} 局采用插入或撤回；在共 {4*cs['eligible']} 条新扰动轨迹中，{f['novel_terminal_paths']} 条与同扰动下所有既有候选的完整公共轨迹均不相同（不等于终局更好）。")
 for key,nm in [('same_scalar','同候选但不读局部事实'),('structural','依结构选候选'),('first','固定最早规则'),('no_confirm','遮蔽整套复验')]:
  diff=[r['gain']['factual']-r['gain'][key] for r in evidence];a,b,c=paired(diff);put(f"- 终局相对「{nm}」：多 {a} 局、少 {b} 局、相同 {c} 局；平均差 {sum(diff)/len(diff):+.5f}。")
 put(f"**练多久，还是试什么？** 事后诊断把已经封存的反事实轨迹拆成两份：每个备选各用前两个扰动选动作，只用后两个测量。联合支持由学习选择的 {gm['learned_last2']:.2%} 到 {gm['selected_with_first2_eval_last2']:.2%}，{d['more_using_probe']} 局提高、{d['less_using_probe']} 局降低、{d['tie_using_probe']} 局相同。这是用更多实际试验换来的定位能力：按每候选四程序计，相比两次都只查一个候选，多 {G['added_conditional_actor_runs_over_testing_only_one_on_two_tapes']:,} 个逻辑程序回合（共享父方案运行可复用）。是事后分割、不是已经部署的同预算算法，也没有证明提高了游戏或调度终局分数。")
 put('## 5. 可以复用的产物与限制')
 rep=j('feedback_v403/replay.json');put('feedback_v403.zip 是从冻结权重和历史库导出的可运行模块，含行动、提问、收实试、整套复验接口。独立读取实际盲测日志重放，成功不诊断，逐步核对问题、公开量、更新、请求和去留。重放计数：'+json.dumps(rep,ensure_ascii=False)+'。')
 put('局限：训练付出了大量主动试验，阶段中看到的约半小时变化不是独立长训练重复；复核的是模拟器内受限干预，观察到的状态变化不是历史终局的全部原因。分辨新扰动、决定下一次试什么、决定换什么与提高未来效用分别评估，不能互相替代。下一件值得做的是：让模型在初次局部假设与实测不符或不足以区分多个做法时，估计额外实试能否改变选择，在同总预算内试最能区分剩余解释的动作。必须与“总选最早”和“额外均匀试”各自对照，少数有分歧的局单列，同时计试错成本。')
 put('源证据：run1/start.json、run1/exit.json、audit1/audit.json、score1/result.json、bench1/result.json、comp_taudit/evidence.json、comp_baudit/evidence.json、comp_gap2/result.json、feedback_v403/replay.json。本次补充审读中，初版成本读取器混用轨迹编号与候选序号，二版及第一次事后差距分析还有 NumPy 整数的 JSON 序列化错误；原始失败日志保留，修正的只读分析重新读取同一批原始记录，没有因这些读数错误重跑模拟、替换样本。')
 zero=D['zero_terminal'];zr=zero['role'];sres=E.get('opposite_then_changed');notes=[]
 notes.append(f"同分也有信息：第一次成对试验终局效用相同的 {zero['n']} 局，预测后续状态方向的 Brier 从仅终局的 {zr['same_scalar']['stage'][0]['after'][0]:.5f} 变为读入当局状态的 {zr['verified']['stage'][0]['after'][0]:.5f}。但用历史权重读实测，并未超过简单照搬或条件频数；这指向经验适用性、置信度与终局行动的联系，不是反馈无效。")
 if sres:
  x,y=sres['verified_steps']
  if x['j']==y['j'] and x['c']==y['c'] and x['s']!=y['s']:notes.append("上面的反例中，模型收到反向结果后，在同一整套、同一时刻、同一个状态量上改押相反方向并再次验证；并未因此更换最后的整套行动。")
 if 'helped' in E and 'hurt' in E:
  h,t=E['helped'],E['hurt'];notes.append(f"决策也有正反实例：同题、相同终局信号，根 {h['root']} 读入局部事实后新扰动效用比遮蔽局部事实高 {h['gain']['verified']-h['gain']['same_scalar']:.2f}；根 {t['root']} 则低 {t['gain']['same_scalar']-t['gain']['verified']:.2f}。案例不是总体优势。")
 idx=next(i for i,x in enumerate(res) if x.startswith('## 4.'));res[idx:idx]=notes
 txt='\n\n'.join(res).replace('|\n\n|','|\n|')
 (P/'RESULTS.md').write_text(txt+'\n',encoding='utf8')
if __name__=='__main__':main()
