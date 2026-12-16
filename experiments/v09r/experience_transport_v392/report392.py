"""Publish descriptive tables from independently read native measurements, no model training or plan selection."""
from pathlib import Path
import json
E=Path(__file__).resolve().parent
def read(p):return json.loads((E/p).read_bytes())
def table(header,rows):
 return '\n'.join('| '+' | '.join(map(str,rr))+' |' for rr in [header,['---']*len(header),*rows])
def rate(n,d,s=100):return f'{s*n/d:.2f}' if d else '—'
def delta(n):return f'{n:+d}'
def push(title,txt):L.extend(['',title,'',txt])
s=read('run1/readout/summary.json');t=read('run1/held_trajectory/summary.json');f=read('fact1/readout/summary.json');m=read('menu1/physical_readback.json');ex=read('run1/exit.json');st=t['training'];L=['# V392｜数据表与证据口径','',f"主训练 {st['seconds']:.1f} 秒，{st['waves']} 波；预热、之后的独立试用和留出不计入这段时间。8 个控制器来源各自有 U/T 两种既有历史。同一根上干预产生的分支、同一来源的请求、同一控制器的两段历史，都不当作独立科学样本。自然早期动作由事前分配的既有主策略/原候选作出，不是事后挑轨迹。下表的机会数只是进入相应决策位置的任务数，不是总体回合胜率。"]
rows=[];P=s['policies'];nms=[('ask','主动成对'),('paired','随机成对'),('ordinary','当前路径补练')]
for k in 'UT':
 for a,label in nms:
  p='blind/'+k+'/'+a+'/';v=P[p+'cur'];q=P[p+'selected'];rows.append([k,label,v['n'],P[p+'own']['net'],v['safe'],v['lost'],v['net'],v['help'],v['hurt'],delta(v['relative']),q['net'],delta(q['relative'])])
push('## 1. 同任务、同初始模型、同每波步数额度的学习器（自然第一步固定）',table(['历史','学习方式','可行动机会','原动作净','末代补新','末代损旧','末代净','改对','改差','末代−原动作','试用选定净','选定−原动作'],rows))
push('口径','只要原有目标丢一项，记 −1；没有丢原有目标且新获指定目标记 +1；其他为 0。净＝补新次数−损旧次数；“改对/改差”是同一起点相对原动作的实测差，不是预测准确率。独立试用只在原动作、练习中留用的行为、当前行为中选择；三批留出不改政策。')
rows=[]
for k in 'UT':
 for a,label in nms:
  nm=k+'/'+a;cur={v:t['trajectory'][nm+'/current/'+v] for v in ['initial','time_600','time_1200','frozen']};rows.append([k,label,*[delta(q['relative']) for q in cur.values()],delta(cur['frozen']['vs_initial'])])
push('## 2. 同一批实走结局上的时长比较',table(['历史','学习方式','历史预热后','约10分','约20分','约30分','30分−预热'],rows)+'\n\n单元格是相对原动作的累计净差。预热并非从零训练。留出样本在各检查点完全相同，末次输出与事前已发的命令逐条对上。')
rows=[]
for k in 'UT':
 for a,label in nms:
  nm=k+'/'+a;q=s['query']['discover/'+nm];c=ex['totals']['discover'];price=sum(c.get(nm+'/'+nm0,0) for nm0 in ['preview','term','other_preview']);v=s['conditions'].get('discover/'+nm,{});rows.append([k,label,price,q['n'],q.get('complete_pair','—'),q.get('any_strict','—'),rate(q['any_strict'],price,1000) if 'any_strict' in q else '—',v.get('directional_gain','—'),v.get('wrong','—'),v.get('no_difference','—')])
push('## 3. 在线真实提问：查到分歧不等于解释成立',table(['历史','方式','发现期付费步','自然根','有两条完整路','任意一对严格反转','每千步反转数','猜方向对','方向错','不分方向'],rows)+'\n\n“严格反转”是同根两种早期行为后，同一对后续请求的优劣方向翻转。“猜方向对”是跨两根条件比较的双重差有预期方向，不等于严格反转。普通补练不购买另一条早期路，反转不可观测，不填0。各方法共享上游环境和真实初始记忆；按实际终局/前缀步独立计费，可有不同余额；物理实走按同批相同请求去重。')
rows=[]
for k in 'UT':
 for a,z0 in nms[:2]:
  q=t['query'][k+'/'+a];spent=q['prefix']+q['term_and_other'];rows.append([k,z0,spent,q['complete_roots'],q['asked_strict'],rate(q['asked_strict'],spent,1000),q['anystrict'],q['direction_correct'],q['wrong'],q['tie']])
push('## 4. 固定同一个末代模型，只替换挑问题的方法',table(['历史','发问方式','同价模拟支出','双路根','提问本身严格反转','每千步命中','任意一对反转','猜方向对','错','平'],rows)+'\n\n用主留出中已经确实走过的动作进行离线等价计费；不是另跑或另训。先由不见终局的同一个模型排好问题，再用已实走结果读答案。只在独立池里比较两种提问器。')
rows=[]
for k in 'UT':
 for name in ['reuse','average_gap','scope','paired_net','natural_net']:
  z=s['forecast']['blind/'+k+'/ask/'+name];q=P['blind/'+k+'/ask/'+name];rows.append([k,name,round(z['sq']/z['n'],5),rate(z['pair_correct'],z['effective_pairs']),rate(z['strict_right'],z['strict']),q['net'],delta(q['relative'])])
push('## 5. 把另一条路的经验拿过来，修正有没有用？',table(['历史','头','中心化动作误差','有分歧时排对(%)','严格翻转时排对(%)','直接按头选择的净','相对原动作'],rows)+'\n\nreuse 直接借用；average_gap 平均修正；scope 模型自己学习的条件树；paired_net 学习同根条件差；natural_net 直接学自己的自然路径。预测误差更小与行动更好须分别判断。')
rows=[]
for nm,z in t['focal'].items():
 if nm.endswith('/incoming3'):rows.append([nm.split('/')[0],z['n'],z['nat_better'],z['nat_worse'],z['nat_tie'],z.get('paired',0),z.get('donor_better',0),z.get('donor_worse',0),z.get('strict',0)])
push('## 6. 原 V391 源3/T节点8右边、原动作是3：请求2实际是否好于3？',table(['另一分支的位置','自然例','自然好','自然差','自然持平','另一可试','另一好','另一差','两路严格反转'],rows)+'\n\ncombined 为总数，same_right 指两条早期路都满足同一旧条件，other_left 指转到该节点另一侧，elsewhere 指不经过它，ended 是未到达后续位置。其余“原动作不是3”的情况在机器记录 all 字段。小样本不作总体推断。')
rows=[]
for k in 'UT':
 for name in ('request','execution','both'):
  z=f['facts'][k+'/'+name];p=f['policies']['blind/'+k+'/'+name];rel=f['mechanism'][k+'/all_same/'+name];rows.append([k,name,f"{z['joint_nll']/z['n']:.5f}",f"{z['joint_brier']/z['n']:.5f}",str(rel['correct'])+'/'+str(rel['informative']),p['net'],delta(p['relative'])])
push('## 7. V392F：预测时分开请求和执行；出手前对未知回执和参考终局求和',table(['历史','终局模型输入','联合负对数似然','Brier误差','同执行且有净差：行动前排对','按该头直选净','相对原动作'],rows)+'\n\n这是共享编码器的竞争解释，不宣称独立训练/等参数。未来回执和参考结局只用作练习后的标签，没有喂给行动器；另有事后给定真实执行的机理诊断，不与行动前指标并列。')
rows=[]
for k in 'UT':
 z=f['opportunity'][k];h=m['historical_fact1_diagnosis'][k];rows.append([k,z['n'],h['natural_possible'],h['outside_natural'],h['in_natural_but_gate_misses'],h['natural_gained'],h['only_early'],h['alt_outside'],h['alt_in_but_late_misses'],h['alt_realizable'],h['actually_gained']])
push('## 8. 瓶颈分解：没提出、没选中，还是第一步走迟了？',table(['历史','机会数','自然路有改善解','候选中无好动作','有却没选','实际改善','只有换先手有解','换后候选无解','有却没选','固定换先手能做到','完整策略真做到'],rows)+'\n\n这是所有合法试过的动作给的回顾性参照，不是训练老师；推断时没有这张表。最后三项“换后无解/有却没选/固定换先手能做到”之和是此前的“只有换先手有解”。')
rows=[]
for k in 'UT':
 for nam in ('own','old_late','literal_late','expanded_late','chosen_late','old_whole','literal_whole','expanded_whole','chosen_whole'):
  z=m['policies']['blind/'+k+'/'+nam];rows.append([k,nam,z['n'],z['safe'],z['lost'],z['net'],delta(z['relative'])])
push('## 9. V392M 新起点复验：从亲自尝试过的命令中直接提出改法',table(['历史','方案','机会数','补新','损旧','净','相对原动作'],rows)+'\n\nold 只能在原动作和3个事实头提名中断定；literal 可按实际反馈在原动作和四个直接命令中选；expanded 二者都能选。三者用原事实网络、相同反馈、完全相同的晚期树分区和收缩；原有四个选项的估计逐节点数值相同。late 固定自然先手，whole 可按各自完整延续的实际效果另学第一步，chosen 是试用在 old/expanded 中事前选定。')
rows=[]
for k in 'UT':
 for name in ('all','old_could_not_help','old_could_help','no_gain_available'):
  z=m['opportunity'][k+'/'+name];rows.append([k,name,z['n'],z['novel_action'],z['novel_help'],z['novel_hurt'],z['help_vs_own'],delta(z['net_vs_old'])])
push('## 10. 更多可提名动作实际帮到了谁，又伤到了谁？',table(['历史','自然路子集','机会','选旧提名外','新动作优于旧门','新动作差于旧门','比原动作好','合计相对旧门'],rows)+'\n\n这里“旧门”是原晚期策略；“原动作”是继承的当前动作，二者不同。此项比较固定原事实编码器，没有为增加动作而给它额外训练或正确动作标签。')
push('## 原始产物入口','主训练 run1/exit.json、run1/readout/summary.json、run1/held_trajectory/summary.json；事实学习 fact1/readout/summary.json；提名修订 menu1/physical_readback.json。文件夹按来源、阶段和批次保留事前命令、回执、终局与未采用策略。')
(E/'TABLES.md').open('x',encoding='utf8').write('\n'.join(L)+'\n')
