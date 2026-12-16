from shared415 import *
import math
def fmt(v,k=6):return f'{v:+.{k}f}'
def total(x,key):return sum(r[key] for r in x)
def nform(x):return f'{int(x):,}'
if __name__=='__main__':
 p=ROOT;A=read(p/'blind1'/'audit.json');F=read(p/'fit1'/'exit.json');Hh=read(p/'practice1'/'audit.json');E=read(p/'blind1'/'exit.json');O=read(p/'opportunity1'/'result.json');R=read(p/'blind1'/'retention.json');pkg=read(p/'package.json')
 c=A['counts'];n=c['eligible'];G=A['families'];long=G['long'];short=G['short'];fix=G['oldprobe'];ph=A['physical'];counts=[u['counts'] for u in Hh['sources']];fit=F['checkpoints'];dur=read(p/'practice1'/'exit.json')['wall'];rows=[]
 add=lambda x='':rows.append(x)
 add('# V415｜让实际反馈决定下一次该试什么');add()
 add('同一局失败、同一套候选、同样三张实试票。算法先付第一张共享试验票，接着提出一个可运行的探针 A，以及看到不同结果后可能去试的 B 或 C。A 的结果不是原因标签，B/C 只是候选。每条路径都要亲自执行，最终是否留下仍由这三次实际证据决定。下表的效用均相对同扰动原操作；它不是成功率，也不代替试验成本。')
 add();add('## 真正增加的训练');add()
 add(f"- 新采 {nform(total(counts,'ordinary'))} 次普通首局，{nform(total(counts,'eligible'))} 个可调查失败。对每例的整个合法菜单实际检查：{nform(total(counts,'all_menu_visits'))} 次候选执行，其中 {nform(total(counts,'whole_trial_visits'))} 次双步。新增采集墙钟 {dur/60:.2f} 分钟。此前测试集未进训练。")
 add(f"- 三份参与拟合的历史分别有 {', '.join(nform(x) for x in F['sizes'])} 个案例，另留 {F['validation_roots']} 个全菜单案例作验证。网络 {nform(F['parameters'])} 个可训练参数，本地 CPU 有效优化 {F['active']/60:.2f} 分钟，实际 {nform(F['steps'])} 步。数据采集、梯度优化和最终评估分别计时。")
 add('|同一训练轨迹的固定快照|更新步|抽取案例次数（含重放）|接触不同训练案例|持出：探针回执 NLL|持出：后续终局类别 NLL|持出：候选对差值 MSE|');add('|---|---:|---:|---:|---:|---:|---:|')
 for label,k in [('5分钟','short'),('30分钟','long')]:
  v=fit[k];val=v['validation'];add(f"|{label}|{nform(v['step'])}|{nform(sum(v['draws'].values()))}|{nform(sum(v['unique']))}|{val[0]:.6f}|{val[1]:.6f}|{val[4]:.6f}|")
 add('上述误差越低越好，所有指标均为预定快照；重复抽取历史、同病例上的判断扰动，都不是新的独立病例。');add()
 add(f"## 主盲测：{nform(c['ordinary'])} 个新首局，{nform(n)} 个调查失败，八个来源、两条模拟任务线");add()
 add('|决策机制|平均终局效用增量/失败|目标位增量/失败|有益 / 有害留用|配对票数|含普通首局的行动环境步/失败|');add('|---|---:|---:|---:|---:|---:|')
 labs={'read':'30分钟：自选探针，读真实回执再选','book':'30分钟：同探针同候选，提前定好','coin':'30分钟：同探针同候选，预先掷硬币','short':'5分钟：自选探针，读后再选','sbook':'5分钟：同探针同候选，提前定好','oldprobe':'30分钟：固定为旧探针，读后再选','obook':'30分钟：固定为旧探针且提前定好','v414b':'原 V414b（实践改选校正）','v411':'原 V411（边做边学）'}
 for k,label in labs.items():
  f=A['flow'][k];add(f"|{label}|{fmt(f['net']/n)}|{fmt(f['goal']/n)}|{f['good']} / {f['bad']}|{nform(f['tickets'])}|{(f['paid_steps']+f['regular_steps'])/n:.2f}|")
 add(f"所有组留用后都用八个新扰动评价。共原生运行 {nform(ph['episodes'])} 回合、{nform(ph['steps'])} 步，含对照重用、参照、{nform(c['extra_observer_programs'])} 次额外的观察者候选及回访，不能当成独立科学 N。")
 add();add('## 反馈到底在哪一环改变了结果？');add()
 add('|同组内部：读回执 vs 提前决定|实际最后试法改变|由此最终留用改变|实际回访更好 / 更差|对照两条可选分支：效用确有不同 / 其中选对|平均效用差/失败|');add('|---|---:|---:|---:|---:|---:|')
 for key,lab in [('long','30分钟自由探针'),('short','5分钟自由探针'),('oldprobe','30分钟，强制旧探针'),('legacy','原 V414b 的原定与反馈提议')]:
  f=G[key];add(f"|{lab}|{f['switch']}|{f['switch_changes_keep']}|{f['switch_better']} / {f['switch_worse']}|{f['informative']} / {f['picked_better']}|{fmt(f['realized']/n)}|")
 add('判别力分两件事：真实测量两条路是否有差别，以及模型有没有挑中较好的一条。两条都不留用时，不能说模型找对了原因。旧 V414b 的两个提议有时原本就相同，并非此处均被强制给出两个不同的候选。')
 add('|另一份回执能否替代本次回执？（独立于主比较的配对方式，不是独立实验）|同例8个探针扰动中，选择曾变化的病例|实际回执比提前定好|实际回执比同例打乱回执|改选价值预测：先验 → 读后 MSE|');add('|---|---:|---:|---:|---:|')
 for key,lab in [('long','30分钟自由探针'),('short','5分钟自由探针'),('oldprobe','30分钟固定旧探针')]:
  f=G[key];add(f"|{lab}|{f['rot_route_varies']}|{fmt(f['rot_actual_minus_pre']/n)}|{fmt(f['rot_actual_minus_sham']/n)}|{f['sqerr_before']/n:.6f} → {f['sqerr_after']/n:.6f}|")
 add('每个病例的八个已实测扰动中，实际 A、最后一次试验、替代 A 的回执用三个不同扰动，剩余五个才用于评价。替代回执只改“接下来试什么”，不改变最终留用所要求的真实回执。每个病例内部先求平均。')
 add('|来源|可调查病例|30分钟 读−提前|5分钟 读−提前|30分钟 读−同例打乱|');add('|---|---:|---:|---:|---:|')
 for z in A['by_source']:
  nn=z['counts']['eligible'];ll=z['families']['long'];ss=z['families']['short'];add(f"|{z['i']}|{nn}|{fmt(ll['realized']/nn)}|{fmt(ss['realized']/nn)}|{fmt(ll['rot_actual_minus_sham']/nn)}|")
 add();add('## 选错问题，还是候选里本就很难分清？');add()
 w=O['witness'];add(f"在不参与拟合、整张候选菜单都有实测记录的 {w['n_roots']} 个验证失败中，先用一套扰动和前半未来评价，每例只挑一个“两个探针回执应使候选优劣倒转”的最强见证；{w['any_first_pair']} 例找到。保持这两个探针回执不变，换最后实试扰动和后半未来评价，{w['replicated_first_pair']} 例仍有相同的两个严格符号。30分钟模型自己先提出的那一对：初次可见 {w['chosen_pair_discovery']}，复验 {w['chosen_pair_replicated']}。这是窄的复现标准、有限扰动，不是世界中不存在其他可能原因的证明。")
 add('|相同持出实践记录上的提问目标|平均最终效用增量|实际回执−预定|实际回执−同例打乱|四个实测探针回执中会改变选择的病例|');add('|---|---:|---:|---:|---:|')
 for k,lab in [('short_total','5分钟 / 预期最终行动价值'),('short_info','5分钟 / 看清再改的价值'),('long_total','30分钟 / 预期最终行动价值'),('long_info','30分钟 / 看清再改的价值')]:
  d=O['metrics'][k];nn=d['n'];add(f"|{lab}|{fmt(d['after']/nn)}|{fmt(d['actual_minus_pre']/nn)}|{fmt(d['actual_minus_sham']/nn)}|{d['any_route_variation']}|")
 add('这是完整历史面板的事前规定的离线比较，不是对正式盲测重新挑选策略。额外测试的目标是“回执能带来多少有用的改选”，每个问题至少保留在该问题下事前预期最好的候选。')
 d=R['groups']['both_original'];add();add('## 未留用是否意味着没有有价值的事实？');add()
 add(f"主盲测中两条备选在各自三票下均保留原操作的 {d['n']} 例里，至少有一条实测候选在前后两组四次回访都比原操作好：{d['any_good']} 例；至少一条两半都更坏：{d['any_harm']} 例。若把模型实际提名的最后一条一律留下，{d['blind_keep_good']} 例在八次均值上更好、{d['blind_keep_harm']} 例更坏，累计净差 {fmt(d['blind_keep_gain'],3)}。不能把只挑正例误说成普遍应该放宽留用。")
 add(f"若观察者额外掏出四个测试，只在最好的候选为正时提名一个，再用另外四个测试：{d['first_half_chooses']} 次提名，复测 {d['second_half_good']} 好、{d['second_half_harm']} 差、{d['second_half_tie']} 同。观察者这些测试不是学习者本轮免费拥有的票。")
 add();add('## 可使用与复核的产物');add()
 add(f"- [可独立载入的 NumPy 提问组件](feedback415.zip)：{nform(pkg['bytes'])} 字节；隔离解包，在 {pkg['cases']} 个已发生病例上从公共轨迹重新得到同一探针、备选、下一试和留用；[输入接口说明](USE.md)。")
 add('- [建模目标](MODEL.md) · [网络与损失推导](LEARNING.md) · [训练结束记录](fit1/exit.json) · [完整逐来源计数与正负例](blind1/audit.json) · [未留用分析](blind1/retention.json) · [完整菜单检查](opportunity1/result.json) · [训练与盲测设计](PROTOCOL.md) · [原始接线审计失败与修正](WIRE_NOTE.md)。')
 add('- 实验没有改变底层控制器，固定了动作语言和实证留用规则；不等于模型发现了自然语言因果解释、从零发明干预或已经获得跨环境通用能力。')
 (p/'RESULTS.md').write_text('\n'.join(rows)+'\n',encoding='utf8');print('RESULTS.md',n,'cases')

