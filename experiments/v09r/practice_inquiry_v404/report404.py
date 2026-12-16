"""Reader-facing results assembled only from completed native and stored audits."""
from pathlib import Path
import sys,json
P=Path(__file__).resolve().parent
def j(n):return json.loads((P/n).read_bytes())
def nfmt(v):return f'{v:,}'
def plus(v):return f'{v:+.5f}'
def trio(v):return ' / '.join(str(z) for z in v[1:])
def main():
 A=j('score1/result.json');C=A['audit'];G=A['groups'];M=G['multi'];V=G['all'];f=M['roles']['active'];Z=j('public_evidence/result.json');Z0=Z['all'];AA=Z0['methods'];Y=j('reuse_evidence1/result.json');B=j('reuse_pr1/banks.json');H=j('dose1/result.json')['multi'];EX=j('score1/examples.json');rep=j('feedback_v404/replay.json');res=[];p=res.append
 p('# V404｜用同样的试错预算区分原因，并把经实践的改法带到新的普通任务')
 p('本轮分三次实测：A 在真实失败后，模型根据第一次试验决定第二次查什么；B 把经过整套试验的改法作为历史参考，在未见过的新任务中行动；C 针对 B 暴露的迁移问题，让模型在新情境里实际比较旧改法、该改法的原方案和自己现用的方案，再决定留哪套。三个环节分别检验，还不是同一条在线经历中的持续学习。')
 p('同样的调查次数下，读到第一次试验结果再决定要不要换个解释，比机械重复更能找出可复现的局部作用，但与一个简单的换查规则很接近。在新任务里，自己试过再决定好于直接照搬；看到更多局部事实虽然会改变决定，却没有比只看当次试验的终局做出更好的整体选择。')
 n=C['counts']['practice'];b=C['counts']['blind'];ct=C['cost']['practice'];a=C['admissions']
 p(f"## A. 训练与实试\n\n实际互动和训练 {C['elapsed']/60:.2f} 分钟，{C['waves']} 波；主采集器含初始化和盲测 {C['wall']/60:.2f} 分钟。8 个来源各有两条相关经历线。练习 {n['normal']:,} 个普通任务，{n['failed']:,} 次失败，{n['eligible']:,} 次有可干预的早期差异；{ct['episodes']:,} 个实跑回合、{ct['steps']:,} 环境步包括调查、对照、参照与锁定后的教学，不是独立科学样本。{a['competitions']} 次整套调查策略的新任务比较中，{a['adopted']} 次实际更换了随后采用的调查器。普通起始策略在 A 固定，不冒称已经改善了初始动作。")
 p(f"盲测 {b['normal']:,} 个普通任务：{b['normal']-b['failed']} 次成功没有诊断，{b['failed']} 次失败，其中 {V['n']} 次可测试至少一个操作、{M['n']} 次有多个候选。每个可调查根每组均实际付出 12 个行动回合及 4 个参照回合：原/替代父方案一次，两次各四程序的动作拆分试验，最后整套与原方案一次新扰动确认。重复试也是新扰动，不是缓存同一条回执。各组物理步数可不同，组间共享的相同回合只在实际总成本计一次。")
 p('模型不必找全原因。局部解释成立的检验是：新扰动下，替代整套、向原整套插入这一操作、从替代整套撤回同一操作，三项有方向的变化都支持事前提出的结果。这个比例与终局效用分别计算，不把解释正确当作任务已完成。未观测到某时刻不当作支持。')
 p('| 第二次实试策略（多候选失败局） | 另查而非重复 | 新扰动局部联合支持率 | 实际留用整套的平均终局效用差* | 完整方法局部较好 / 较差 / 相同** | 完整方法终局较好 / 较差 / 相同** |\n|---|---:|---:|---:|---|---|')
 labels=[('active','学习是否换查'),('repeat','总重复最早动作'),('uniform','均匀抽候选，允许重复'),('other_uniform','均匀另查，不重复'),('miss_challenge','首次不支持就查下一个，否则重复'),('static','第二问不读第一次实试，之后读事实'),('solo_scalar','只读拆分试验的终局，自己选第二问'),('yoked_scalar','第二问固定与完整相同、只读拆分终局'),('no_final','同样实试但遮蔽最后整套回执')]
 for key,title in labels:
  q=M['roles'][key];p(f"| {title} | {q['choices']['second_else']}/{M['n']} | {q['support']:.2%} | {plus(q['gain'])} | {trio(q['local_active_minus'])} | {trio(q['utility_active_minus'])} |")
 p('*每个完整策略相对该失败局原整套，在 4 个新扰动的平均效用差。效用不是成功率：丢失参照已达的目标记 −1，否则新增所查目标记 +1，其余 0。**每个根计一次，不把同一根的四次扰动算作四个独立受试者。各来源/线别见 score1/groups.csv。')
 p(f"在多候选组，有无第一次实测（与独立学得的静态读法比）使第二个问题在 {M['inquiry']['q_vs_static']} 局不同；与仅终局、自选调查的对照相比，第二问在 {M['inquiry']['q_vs_solo_scalar']} 局不同，真正跑出的第二次拆分轨迹在 {M['roles']['solo_scalar']['choices']['physical_second_changed_vs_active']} 局不同。完整法最后确认使 {f['choices']['confirm_reverses']} 局的‘用/不用’相对确认前改变；与遮蔽当局局部事实、问同样问题的对照相比，最终完整做法在 {M['inquiry']['whole_final_diff_vs_same_scalar']} 局不同。")
 for sub,desc in [('first_supported_multi','首次支持'),('first_not_supported_multi','首次没有支持'),('first_equal_terminal_multi','首次四程序终局效用都一样')]:
  z=G[sub]
  if z['n']:
   v=z['roles']['active'];p(f"- {desc}：{z['n']} 局中 {v['choices']['second_else']} 局另查；在这些局里，学习方法与总重复的支持率分别为 {v['support']:.2%} 和 {z['roles']['repeat']['support']:.2%}。")
 z=M['first_brier_before_after_copy_frequency'];p(f"对最早操作的同一问题，后续四个扰动上的二类 Brier（越低越好）为：实试前 {z[0]:.5f}、读完第一次实试 {z[1]:.5f}、直接复制最近这次是否支持 {z[2]:.5f}、在本轨前序练习中按当前联合观测统计 {z[3]:.5f}。这次预测的是三个真实干预差异的联合，不是 V403 单个传感器的预测，两个版本的数值不能直接相减。")
 if 'local_help' in EX:
  x=EX['local_help'];l=x['loc']['active'];p(f"例：来源 {x['i']}/{x['k']} 的普通失败根 {x['root']}，实际有过动作差异的时刻 {x['ts']}。完整方法第二次查时刻 {x['ts'][x['q']['active']]}，最终把时刻 {x['ts'][l]} 列为首选解释，四个新扰动中 {int(x['support']['active']*4)}/4 联合支持；总重复为 {int(x['support']['repeat']*4)}/4。两者对应留用整套的效用差各为 {x['raw_gain']['active']:+.2f}、{x['raw_gain']['repeat']:+.2f}。不是给这一步定‘失败责任占比’。")
 if 'local_hurt' in EX:
  x=EX['local_hurt'];p(f"反例同样保留：根 {x['root']}，活动法与重复法在新扰动上的局部支持比例分别为 {x['support']['active']:.0%}/{x['support']['repeat']:.0%}；效用差 {x['raw_gain']['active']:+.2f}/{x['raw_gain']['repeat']:+.2f}。")
 p('## 练久一点是否就更好？\n\n用同一批封存的完整干预菜单比较四个真实快照。各自按先后顺序只取第一次实测、自己所问的第二实测、下一份独立整套确认；末两份扰动只评价，不参与选择。这里是对已实际执行的完整菜单做配对重放，不是另做四轮在线训练或挑最佳计时点。')
 p('| 实际已采用的快照 | 多候选新扰动局部支持 | 留用整套的平均效用差 | 相对起始版本，第二问改变的根数 |\n|---|---:|---:|---:|')
 for n,t in [('initial','起始'),('min10','约 10 分钟'),('min20','约 20 分钟'),('last','约 30 分钟')]:
  z=H[n];p(f"| {t} | {z['support']:.2%} | {plus(z['gain'])} | {z['testing_changed_from_initial']} |")
 p('## B. 在新普通任务中，历史改法能否在失败前用出来？')
 f0=j('public_fit/fit.json');bn=Y['bank'];p(f"截至 A 的约 10 分钟快照，{bn['actual_whole_nominees']:,} 个来自既往失败的局部改法已经作为完整方案亲自复验，其中 {bn['retained']:,} 个当时留下，其余也保留为带结果的历史，不判永久无效。用这些经历向 {f0['roots']} 个全新的普通任务提议单动作改法，并与其完全相同的父程序真实配对学习。强普通基线也使用同一批任务训练，可从原七个整套槽位中选（相同程序去重）。两种反馈学习器共享相同历史候选和新练习标签；差别是能否读捐赠旧案例的局部实测与整套确认等细节。")
 p(f"最初的受体头将实验来源号和 U/T 线别用作条件，不能称只看现场。修订的交付头在训练和行动时都移除了这两项特征；编号仅用于找到本学习者自己的基础控制器和历史库。修订发生在它的新普通盲测前，不按结果选优。在另一批已物理执行完整菜单的 768 个新任务上锁定是否采用完整策略（记录重放），详细历史组 {Z['admissions']['rich']}/16 条训练线通过，仅结构组 {Z['admissions']['struct']}/16 条通过。最终在 {Z0['n']} 个此前从没用过的普通任务上，真正先决定再执行，不做本局失败归因，评价参照在行动后才运行。")
 p('| 公开状态普通策略 | 成功率 | 相对强普通基线的平均效用差 | 胜 / 负 / 平 | 选择了历史单项改法 | 相对完全相同的父程序：胜 / 负 / 平 |\n|---|---:|---:|---|---:|---|')
 for n,title in [('inherited','继承的普通默认'),('base','同数据训练、从原整套中选'),('rich','看详细历史，未应用准入'),('struct','同候选、遮蔽旧案例细节，未应用准入'),('admitted_rich','实际部署：看详细历史，通过才替换'),('admitted_struct','实际部署：遮蔽旧案例细节，通过才替换'),('nearest','最近且原先留下过的提议'),('uniform','随机历史提议')]:
  z=AA[n];p(f"| {title} | {z['success']:.2%} | {plus(z['vs_base'][0])} | {trio(z['vs_base'])} | {z['chose_edit']} | {trio(z['vs_exact_parent'])} |")
 q=AA['admitted_rich'];v=AA['rich'];p(f"真正部署的详细历史组，在 {q['chose_edit']} 个新任务上用了历史单项改法；其中 {q['fired']} 局确实遇到了被替换的原请求、{q['different_from_parent']} 局改变了实际公开轨迹。不能把选到不同父程序的收益算给局部改法。若不经准入，提议 {v['chose_edit']} 局，{v['fired']} 局触发、{v['different_from_parent']} 局实际轨迹改变。已标识版本另在 {Y['groups']['blind']['n']} 个不同任务上完成比较，结果另列 reuse_evidence1/result.json，不与去编号组混为同一批。")
 p('## 可复用产物与证据\n\nfeedback_v404.zip 是可独立导入的 NumPy 推理模型、实际案例记忆和冻结参数，保留调查与普通行动两个独立入口。逐步比对实际盲测日志，计数：'+json.dumps(rep,ensure_ascii=False)+'。模型学习的是有限的单请求干预、如何试它及何时采用整套；没有证明掌握开放世界归因或自主发明任意假设语言。各实验的总回合、外部参照、筛查与独占干预原始记录分别计数。')
 p('证据入口：run1/exit.json、audit1/audit.json、score1/result.json、score1/groups.csv、dose1/result.json、reuse_evidence1/result.json、public_fit/admission.json、public_evidence/result.json、feedback_v404/replay.json。首次接线测试保留了读审代码的目录变量被时间索引覆盖、迁移试运行漏显式导入效用函数、JSON 列表未转数组、读取器未识别正常扰动记录的失败；修订与正式采集分开，没有重跑旧 V403 或用失败当成绩。')
 C2=j('recipient_evidence/result.json');K=C2['eligible'];KN=C2['all'];g2=K['roles']['current'];kk=j('recipient_fit/fit.json');where=next(i for i,x in enumerate(res) if x.startswith('## 可复用产物'))
 more=['## C. 先在新情境亲自试一次，能不能避免照搬旧经验？',
 f"由 B 暴露的问题引出。在另外 {KN['n']} 个新受体中，只有 {K['n']} 个事前有迁移提案，才为该受体支付新试验；其余正常做，不调查。试验在同一练习扰动上分别跑强普通默认 B、提议的父方案 P、完整改法 E，再以真实的当前终局差及预先指明的局部方向，判断接下来留下 B、P 还是 E；不是单看旧供体当年得了几分。校准来自早前独立的 {kk['independent_recipient_training_roots']} 个有提案受体，每根总权重一份。随后才执行该新受体的自然任务与三个新扰动，锁定后四结果均不用于选做法。",
 '| 有提案受体：选择方式 | 最后留 B / P / E | 新后果平均效用 | 相对普通 B 平均差 | 对 B 胜 / 负 / 平 |\n|---|---|---:|---:|---|']
 for key,title in [('raw','直接照用历史改法 E'),('past','只用历史/当前试验遮蔽'),('follow','直接跟随一次试验得分最高者'),('terminal','过去经验＋本次整套终局'),('current','过去经验＋本次整套终局和局部事实'),('base','不加练、直接普通 B')]:
  a0=K['roles'][key];nb=' / '.join(str(a0['choices'].get(str(q),0)) for q in (0,1,2));more.append(f"| {title} | {nb} | {plus(a0['utility'])} | {plus(a0['vs_base'][0])} | {trio(a0['vs_base'])} |")
 more.append(f"在同样有提案的根上，详细亲测相对直接迁移是 {trio(g2['vs_direct'])}（较好/较差/相同），相对仅看本次终局是 {trio(g2['vs_terminal_only'])}。加看当前局部事实在 {K['changed_from_terminal']} 局改变了整套选择；与只看历史的校准版相比改变 {K['changed_from_prior']} 局。原本无提案的 {KN['n']-K['n']} 局没有改法也没有试验。相较直接执行普通 B，实验性路径实际需多付 {K['practice_actor_episodes']} 个逻辑行动回合（{K['practice_actor_steps']:,} 环境步）及 {K['practice_refs']} 个参照（{K['practice_ref_steps']:,} 步）；当 B 与 P 实为同一程序可复用轨迹。不能只凭重用后效用把额外试验视为免费，或据此断言胜过把同成本拿来训练强基线。")
 zz=C2['equal_pilot_terminal']
 if zz['n']:more.append(f"三套程序当次终局相同的 {zz['n']} 个受体中，局部事实单独让选择在 {zz['changed_from_terminal']} 个受体与同终局读法不同；后续效用配对为 {trio(zz['roles']['current']['vs_terminal_only'])}。这里的量是 E 对其父程序 P 的同一通道/时刻，不等于重新证成整套三向归因，更不是失败责任百分比。")
 more.append('C 由 B 的结果启发、使用另一批新根，是单独的有限检验。证据：recipient_probe_protocol.md、recipient_fit/fit.json、recipient_evidence/result.json、recipient_evidence/recipients.jsonl.gz。')
 more.append('下一步应把“这一步是否改变了局部状态”与“这个改变能否避免以后重犯、又要花多少次试验”分开学习；分别估计编辑相对原方案、原方案相对当前默认方案的作用。用相同总交互预算的普通练习和直接跟随试验结果作对照，才能判断什么时候值得调查。这是后续问题，不是本轮已经证实的收益。')
 res[where:where]=more
 res.append('全套可运行交付为 feedback_v404_complete.zip。另含第三个主动试验入口（recipient_adapter404.Recipient）；对该入口的真实新任务逐步重放见 feedback_v404_complete/recipient_replay.json。')
 text='\n\n'.join(res).replace('|\n\n|','|\n|');(P/'RESULTS.md').write_text(text+'\n',encoding='utf8')
if __name__=='__main__':main()
