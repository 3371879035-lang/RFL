from pathlib import Path
import json
from collections import Counter
p=Path(__file__).resolve().parent
def read(f):return json.loads((p/f).read_text(encoding='utf8'))
A0=read('run1/readout/all.json');A=A0['metrics'];L=read('run1/learning_v2/all.json')['metrics'];B0=read('fork2/readout_v2/all.json');B=B0['metrics'];F=read('fork2/localize/all.json');S=read('sleep1/fit_done.json')['metrics'];S1=read('sleep1/blind_done.json');R=read('route1/readout/all.json');END=read('run1/exit.json');Q=read('run1/practice_end.json');out=[]
def say(s=''):out.append(s)
def tab(head,rows):
 say('| '+' | '.join(head)+' |');say('|'+'|'.join(['---']*len(head))+'|')
 for row in rows:say('| '+' | '.join(str(v) for v in row)+' |')
 say()
def sign(x):return f'{x:+d}'
def dot(x):return f'{x:.4f}'
def per(x,n):return f'{100*x/max(1,n):.1f}%'
names={'condition':'模型主动选双情境','matched':'同目标、同两种动作，另选相邻现场','old_query':'沿用上轮问题评分','ordinary':'等预算普通补练'}
K=['U','T']
say('# V396｜同一个改法在哪里有效？实测反馈能否教会学习者选经验、改行动');say()
say(f"热调度可重置模拟器，8 个来源，每个来源两条相关历史 U、T。主训练 {END['practice_seconds']/60:.2f} 分钟、{END['waves']} 波（所有 8 个来源均完成；阶段总墙钟 {END['wall_seconds']/60:.2f} 分钟）；10/20 分钟分别落在第 {Q['marks']['600'][0]}/{Q['marks']['1200'][0]} 波。训练的是解释网络与相对原做法的选择，不是基础控制器全参数预训练。本轮没有重跑追逐地图五组。真实起点、情境、物理回执、预测与实试全部保存。")
say();say('表中所有净效用是相同起点逐项作差后求和，不是成功率或新增成功局数。自然指固定早期程序、后一步照现场默认指令；正负效用来自外部终局中是否保住此前已满足的目标以及是否新增本次目标。不同子实验使用不同新起点，不能横减。')
say();say('## 1. 训练：买到哪些经验，哪些实际区别了方案？')
rows=[]
for k in K:
 for u,nm in names.items():
  z=A['practice'][k+'/'+u];rows.append([k,nm,z['tickets'],z['failed_trigger'],z['actual_different'],z['one_help_one_not'],z['true_opposites'],f"{z['differences_ranked']}/{z['actual_different']}",dot(z['context_ll_minus_wrong']/z['tickets']),z['steps']])
tab(['历史','买哪一对','双情境票','失败触发','两处实际效用差不同','一处帮忙另一处不帮','严格一正一负','提前排对不同效用次序','正确侧−错侧平均事实对数似然','归属这组的实试步数'],rows)
say('票数配平，不假称每组实际环境步数完全相等。等预算普通对手也能学习、提出改变及试用。成本包含参考路和自然+改法；分组成本因真实复用可以有重叠，物理总成本以下面的去重统计为准。')
say();say('## 2. 走过的见证：收到真反馈后，下一次真的不同吗？')
rows=[]
for k in K:
 u='condition';t=L['one_pair'][k+'/'+u];wrong=L['next_questions'][k+'/misbound'];none=L['next_questions'][k+'/no_receipts'];o=A['policy_comparison'][k+'/condition/candidate:condition/misbound'];nr=A['policy_comparison'][k+'/condition/candidate:condition/no_receipt_update'];rm=L['remove_condition'][k+'/condition/no_partition'];inv=L['remove_condition'][k+'/condition/invert_partition']
 rows.append([k,t['tickets'],f"{wrong['different']}/{wrong['n']}",f"{none['different']}/{none['n']}",f"{t['bought_help']}/{t['bought_harm']}/{t['bought_equal']}",f"{o['changed']} / {sign(o['net'])}",f"{nr['changed']} / {sign(nr['net'])}",f"{rm['actions_changed']} / {sign(rm['net'])}",f"{inv['actions_changed']} / {sign(inv['net'])}"])
tab(['历史','四观察窗实际票','后果交换后下一轮选了不同票','去掉实践权重后下一轮选了不同票','一张票改善/损害/不变（同来源新任务总效用）','终点真绑定 vs 颠倒：动作变/净差','终点真绑定 vs 不读：动作变/净差','终点保留 vs 移去条件：变/净差','保留 vs 反转切分：变/净差'],rows)
say('买票时只用公开现场和此前观察，不用新任务终局。这里是同一已训练学习者的机制干预：固定其余组件，改变反馈的绑定方式，重算会选哪个试验/采取哪个行动，并以实际跑过的动作后果计效。不把反复计算在同一批新任务上的变化当成独立试验。')
say();say('### 训练多久与实际任务效果');rows=[]
for k in K:
 for u,nm in names.items():
  end=A['blind'][k+'/'+u+'/candidate'];sel=A['blind'][k+'/'+u+'/selected'];sv=A['service'][k+'/'+u];traj=[sign(L['time'][k+'/'+u+'/'+t]['rel_natural']) for t in ('initial','m10','m20','end')]
  rows.append([k,nm,' / '.join(traj),f"{end['help']} / {end['harm']}",sign(sel['net_natural']),sv['failed'],sv['n']])
tab(['历史','实践方法','同批新起点相对自然净效用：0/10/20/末分钟候选','末次候选比自然好/差案例','整个程序试用后实选者的盲测净差','普通服务失败','普通服务数'],rows)
for k in K:
 gap=A['gap'][k+'/condition'];p0=A['blind'][k+'/condition/candidate'];say(f"- {k}：{p0['n']} 个新起点；{gap['opportunity']} 个确实可改善。捕捉 {gap['won']}，可用的头号备选没有采用 {gap['correct_alt_not_used']}，把头号备选排错 {gap['wrong_top']}；在无改进机会时改坏 {gap['harm_no_opportunity']}。")
say();say('## 3. 同起点改前一步，再看后面的同一个补救');rows=[]
for k in K:
 for role in ('directed','ordinary'):
  key=k+'/'+role;t=B['quartets'][key];b=B['upstream_decomposition'][key];s=B['blind'][key+'/selected'];z=F['forecasts'][key+'/chosen'];rows.append([k,role,t['n'],t['unequal_late_effect'],t['late_effect_reverses_sign'],t['misleading_if_omit_cost'],f"{z['kappa_pred']:+.1f} / {z['kappa_real']:+.0f}",f"{sign(b['natural_change'])} / {sign(b['late_extra'])} / {sign(b['total'])}",sign(s['relative_natural'])])
tab(['历史','取样法','四路实试','早行动改变了补救效用','严格翻符号','漏算前一步导致方向判断变化','选中换路时：预计直接效用/实测','相对固定早步：直接/后续/合计','整套试用后实选 vs 自然'],rows)
ex=B0['examples'].get('U/directed/true_flip')
if ex:say(f"具体例：来源 {ex['source']}，起点 {ex['root']}，早指令 {ex['earlier']}，后面都尝试 {ex['late']}。后段相对各自自然走法的效用是 {ex['real_late_gains']}；换早指令本身的差 {sign(ex['kappa'])}，两段组合的实际差 {sign(ex['total'])}。在相同起点实际试过才知道；不是给某一个传感器分配原因百分比。")
for k in K:
 f=F['comparison'];x=B['quartets'][k+'/directed'];say(f"- {k}：两处分配不同实测事实的 {x['different_facts']} 次上，归属预测对数损失，脑内预想 {x['pre_nll_assignment']/x['different_facts']:.3f}，看见真实现场后 {x['real_nll_assignment']/x['different_facts']:.3f}（低更好）。只用实测真值替换前段预测，合计相对原候选 {sign(f[k+'/directed/fix_natural_only']['relative_full'])}；只替换后段预测 {sign(f[k+'/directed/fix_response_only']['relative_full'])}。这是事后定位，不是可部署方法的成绩。")
say();say('## 4. 不换反馈、不增加参数堆叠，把原做法的代价重新建模');say('旧头把每个早期命令看作待估的绝对值；换道实际上是偏离一个已经有能力的旧策略。新头直接学两条实际自然走法的差，显式把“此处照旧”作为比较原点，让偏离代价可以被观察学成正、负或零。它可以借旧预测，也可利用预期现场回执分布的变化。强对照从相同购买记录只学一个全局换路代价；没有手工扣分、不能看留出终局。B 的失败启发了这项修订；D 在另一批新起点先试整个策略然后盲测。')
rows=[]
for k in K:
 for ro in ('directed','ordinary'):
  m=R['metrics'];base=k+'/'+ro+'/';n=m[base+'relative'];cost=R['comparison'][base+'full'];tag=R['adopted'][k+'/'+ro];rows.append([k,ro,n['n'],f"{m[base+'full']['early_changes']}/{n['early_changes']}",' / '.join(sign(m[base+v]['rel_natural']) for v in ['full','constant','half','relative','fixed_early','selected']),f"{sign(cost['natural_component'])}/{sign(cost['response_component'])}",', '.join(x.split('/')[-1]+':'+str(v) for x,v in tag.items())])
tab(['历史','已有实践来源','新起点','旧头/新头改了早指令','相对自然：旧头/全局/半数早期经验/全部早期经验/不动早步/最终实选','新头−旧头：前段+后段分量','8个来源的完整试用结果'],rows)
say('半数与全部只指早期修正的 24/48 对实践；两者后段表征、学后反馈权重相同。这里只检验早期策略建模，不把旧完整策略落后自动算作反馈的独有收益。')
say();say('## 5. 休整时保留什么？相同经验的配对读回');rows=[]
for k in K:
 d=S[k];s1=S1['metrics'];J=d['jury_pairs'];n=d['bridge_transitions']
 for u in ['reset','column','project','replay']:
  b=s1[k+'/'+u];rows.append([k,u,J,dot(d['prequential_pair_nll_'+u]/J),f"{b['different_reset']} / {sign(b['relative_reset'])}",sign(b['relative_natural']),sign(s1[k+'/'+u+'/adopted']['relative_natural'])])
 say(f"- {k}：用于提出条件的 {d['builder_pairs']} 张票与判断条件可靠性的 {J} 张票整票分开；换代 {n} 次，桥接预测平均 KL：恢复均匀 {d['bridge_kl_uniform']/n:.5f}，照抄同名列 {d['bridge_kl_column']/n:.5f}，投影旧预测 {d['bridge_kl_project']/n:.5f}。只记住旧预测不保证新预测正确。")
tab(['历史','换代处理','独立于拟合表征的裁判票','后续新双情境的平均预测损失','盲测相对重置：改动作/净效用','未筛选候选 vs 自然','整体试用后选择 vs 自然'],rows)
say('reset=每代恢复均匀权重；column=照抄专家编号；project=在旧公开情境上把旧预测蒸馏到新解释，不使用终局；replay=从共同先验按新解释对已付费裁判事实各重读一次，不乘回旧后验。所有方法都在新事实到达之后继续更新。本项复用 A 实际执行过的全部动作比较，未冒充四套独立在线轨迹。')
say();say('## 6. 成本、资料和边界');tab(['分项','物理终局回合（去重）','终局轨迹步数','另计现场预览步数'],[[n,c['episodes'],c['steps'],c['physical_preview_steps']] for n,c in [('A 半小时与随后完整试用/盲测',A0['cost']),('B 额外四路因果对照',B0['cost']),('D 新早期代价头的独立试用与盲测',R['physical'])]])
say('C 复用 A 同一批实测事实及实际动作后果，没有新环境回合。U/T 是同 8 个来源的关联历史，不把来源×时间×动作当独立样本。模型自主选择在给定观测与候选动作族内，不是自主提出任意语言理论。本地可重置模拟器允许同一起点分叉；真实不可复位环境未验证。')
say('初次背景读取在写出训练库前报参数重名；B 初次接线在正式实验前暴露矩阵轴错误，另用新起点开展 v2。B 与 A 学习轨迹的初版只读统计器分别因变量重名、统计键重名失败，原日志保留，未因此重跑正式实验。D 首次启动早于参数文件就绪，未创建实验目录或取得回合；有文件后实际新试运行与正式运行分别保存。')
say('入口：[数学与学习器](MODEL.md) · [早期干预](FORK_MODEL.md) · [休整与经验去重](SLEEP_MODEL.md) · [A 统计](run1/readout/all.json) · [收到一张票后改变了什么](run1/learning_v2/all.json) · [B 实测四分叉](fork2/readout_v2/all.json) · [定位早/晚预测错误](fork2/localize/all.json) · [D 实试](route1/readout/all.json) · [C 配对盲测](sleep1/blind_done.json)。')
with (p/'RESULTS.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(out)+'\n')

