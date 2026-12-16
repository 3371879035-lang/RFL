"""Publish stored measurements without using them to change any policy."""
from pathlib import Path
import argparse,json
E=Path(__file__).resolve().parent
R=('practice','more','never','free','random','active');N=dict(practice='等量普通成对练习',more='预算改作额外普通新练习',never='学过问答、使用时一直不问',free='不问、可按自己的分布换一次想法',random='同批同次数随机问',active='根据实际反馈决定是否问')
def js(p):return json.loads(p.read_bytes())
def pnum(x):return f'{x:+.3f}'.rstrip('0').rstrip('.') if x else '0'
def both(uv):return ' / '.join(uv)
def table(root):
    aud=root/'audit';a=js(aud/'summary.json');v=js(root/'mechanism/result.json');src=[js(aud/(str(i)+'.json')) for i in a['sources']];c=a['cost'];run=js(root/('completion_after_pause.json' if root.name=='run1' else 'exit.json'));O=['U','T'];L=[]
    put=L.append;put('# V382 实测表：公告、实际行动、后果和成本');put('');put('U / T 顺序固定；两者是相同 8 个训练来源的两套继承条件，并非 16 个独立重复。普通任务来源以内不复用训练、试用、冻结测量的起点。数值是次数或明确的工程价格，不是百分比或因果概率。');put('')
    put('## 学习与交互');put('')
    put('|阶段|普通任务起点|适用站点|实际不同路线|路线步|含其余任务及调度前缀的总步|原本已查|新增运营实查|冻结测量另查（不进策略）|');put('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for k,nm in [('practice','训练'),('trial','一次整体试用'),('blind','冻结测量')]:
        q=a['physical'][k];put('|'+nm+'|'+ '|'.join(str(q.get(key,0)) for key in ('opened','eligible','routes','route_steps','steps','inherited_reads','new_operator_reads','new_audit_reads'))+'|')
    put('');put(f"实际训练 {a['train_seconds']:.3f} 秒、{a['waves']} 个完整波次；每个来源、每种继承各有一个学习器。计时包括获取真实反馈、执行及保存，不是纯矩阵求解时长。");put('')
    put('| 每种继承的学习支出 | U | T |');put('|---|---:|---:|')
    for n,desc in [('tickets','有成对实践和真实回答的票'),('candidates','共同试过的额外完整程序（不含父路线）'),('common_steps','这些票上的三条完整程序逻辑步'),('ordinary_extra_cases','普通组改用同额预算增加的新站点'),('ordinary_extra_routes','额外完整程序'),('ordinary_extra_steps','额外实际步'),('changed_next_ticket','只换回上一轮价值校正头就会改变的下一张票'),('live_signal_changed_cmd','公告使五路预案相对边际无读选择改了程序'),('better_probe','训练票上读真实公告比无读选择好的次数'),('worse_probe','训练票上读真实公告比无读选择差的次数')]:
        put('|'+desc+'|'+'|'.join(str(c[k+'_practice_cost'].get(n,0)) for k in O)+'|')
    put('|以实际步结算后的余款|'+'|'.join(str(a['unspent'][k]) for k in O)+'|');put('');put('1 张新查询票 = 1 可转用于额外练习的环境步；训练票累积到足以付两条完整路线才开练，按实际长度结算。普通组知道共同试过的动作结果，不收到从未买过的公告。本轮非从零的纯 RL 对照。');put('')
    put('## 新任务上的候选与留用');put('');put('以 V381 实际留用策略作对照。若相对老一代原始程序补回指定目标且不丢已有成就，Y=+1；失去已有成就 Y=−1，否则 0。表中毛增量是同根的 Y(本方案)−Y(V381) 之和，扣费后再减新查次数/40。整套方案先在另外一批任务试过才可留用。');put('')
    put('|方法|候选毛增量 U/T|候选新问 U/T|候选扣费 U/T|实际留用来源 U/T|留用毛增量 U/T|留用新问 U/T|留用扣费 U/T|');put('|---|---:|---:|---:|---:|---:|---:|---:|')
    b=lambda mode,f,field,div=1:both([pnum(c[k+'_'+mode+'_'+f][field]/div) if field in ('ticks','delta') else str(c[k+'_'+mode+'_'+f][field]) for k in O])
    for f in R:put('|'+N[f]+'|'+'|'.join((b('blind',f,'delta'),b('blind',f,'reads'),b('blind',f,'ticks',40),both([str(a['accepted'][k][f])+'/'+str(len(src)) for k in O]),b('kept',f,'delta'),b('kept',f,'reads'),b('kept',f,'ticks',40)))+'|')
    put('');put('|方法|候选相对 V381 更好 / 更坏 U|同 T|试用期间实际新查 U/T|');put('|---|---:|---:|---:|')
    for f in R:put(f"|{N[f]}|"+'|'.join(f"{c[k+'_blind_'+f]['better']} / {c[k+'_blind_'+f]['worse']}" for k in O)+'|'+b('trial',f,'reads')+'|')
    put('');put('### 每个来源的主动查询：实际试用和冻结候选净增量（扣费）');put('');put('|来源|U 试用|U 留用?|U 冻结候选|T 试用|T 留用?|T 冻结候选|');put('|---|---:|---|---:|---:|---|---:|')
    for s in src:put('|'+str(s['source'])+'|'+'|'.join(row for k in O for row in (pnum(s['trial_ticks'][k+'_active']/40),'是' if s['accepted'][k+'_active'] else '否',pnum(s['cost'][k+'_blind_active']['ticks']/40)))+'|')
    put('');put('## 反馈校正的是提问，还是只把买票次数减少？');put('');put('以下单独隔离提问：固定其余模型、问后五种行动预案、不提问时的行为，以及同一批真的终局。无校正指按模型推演的价值来选问题，不使用实测校正头来选问题。两种无校正遮罩只在冻结后计算，不是参加过整体试用的实际留用选手。');put('')
    put('|如何决定查哪里|新问 U/T|早一步请求不同 U/T|早请求同、后续请求不同 U/T|两步请求均不变 U/T|好 / 坏 U|好 / 坏 T|相对同一免费办法毛增量 U/T|扣费后 U/T|');put('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for role,desc in [('learned','用实际后果校正'),('random_same_number','同次数随机查'),('internal_only','只按模型脑内推演估价'),('internal_same_number','只按脑内推演排序，同次数')]:
        get=lambda k,s:v['total'][k][role+'_'+s]
        put('|'+desc+'|'+'|'.join([both([str(get(k,z)) for k in O]) for z in ('n','early_change','late_only_change','same_actions')]+[f"{get(k,'better')} / {get(k,'worse')}" for k in O]+[both([pnum(get(k,'gross_vs_free')) for k in O]),both([pnum(get(k,'ticks_vs_free')/40) for k in O])])+'|')
    put('');put('|信号和菜单诊断|U|T|');put('|---|---:|---:|')
    for nm,fun in [('原本未查、可实测全部三条路线的站点',lambda k:v['total'][k]['unread']),('三种行动存在不同有符号后果的站点',lambda k:v['total'][k]['any_program_can_change_y']),('严格同样可见输入时的事后净数上界',lambda k:a['bounds'][k]['public_bound']),('每个案例都事后任选的净数上界',lambda k:a['bounds'][k]['per_case_ceiling']),('同输入再按真实公告分开，上界增加',lambda k:a['bounds'][k]['true_split_increment']),('按同输入内打乱的公告分开，上界平均增加',lambda k:round(a['bounds'][k]['random_increment_mean'],2)),('128 个打乱公告的增量 5%–95% 分位',lambda k:str(a['bounds'][k]['random_increment_q05_q95'])),('真实应答相对独立假想应答（按自己学得分布的期望、不含费）',lambda k:round(c[k+'_measure']['true_minus_expected_imagined'],2)),('所有站点都按真实公告行动相对免费办法（不含费）',lambda k:c[k+'_measure']['true_minus_free']),('固定两条候选路线的均方误差：真实答 / 不问 / 假想答',lambda k:' / '.join(f"{c[k+'_measure'][s+'_se']/(2*c[k+'_measure']['n']):.5f}" for s in ('real','bar','imag')))]:
        put('|'+nm+'|'+'|'.join(str(fun(k)) for k in O)+'|')
    put('');put('按同输入打乱时，每个来源、继承和输入组保留确切公告分布；随机分组也会机械提高样本内上界。这里不是部署收益或总体置信区间。假想答从学习器的条件分布抽取，不等于已知环境的真实条件分布。不同来源共享旧研究背景，未做全任务、全价格或总体证明。');put('')
    with (root/'TABLES.md').open('x',encoding='utf8',newline='\n') as f:f.write('\n'.join(L)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='run1');a=p.parse_args();table(E/a.root)
