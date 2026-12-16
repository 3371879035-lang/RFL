from pathlib import Path
import json
from collections import Counter
E=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def tab(h,rows):
    return '\n'.join('| '+' | '.join(str(x) for x in r)+' |' for r in [h,['---']*len(h),*rows])
def div(a,b):return f'{a/b:.4f}' if b else '—'
def main():
    p=E/'run1';ir=E/'irun1';s=read(p/'report/summary.json');f=read(ir/'report/summary.json');cfg=read(p/'start.json')['cfg'];w=read(p/'train_end.json');d=s['counts'];e=f['counts'];src=cfg['sources'];by=[read(p/'report'/f'{i}.json') for i in src];bi=[read(ir/'report'/f'{i}.json') for i in src]
    def c(k):return Counter(d.get(k,{}))
    def u(k):return Counter(e.get(k,{}))
    doc=['# V388｜实践、迁移和受控干预的完整数表','U 和 T 是相同八来源的两种继承历史，不当成十六个独立样本。任务有两项目标，净数按每一真实起点与其保持路线比较：无损补救指定目标 +1，丢失已有目标 −1，其余 0。自然条件分组不是因果干预。']
    rows=[]
    for ph,z in s['physical'].items():rows.append(['主试验',ph,z['opened'],z['routes'],z['steps']])
    for ph,z in f['physical'].items():rows.append(['早期选择干预',ph,z['screened'],z['routes'],z['route_steps']])
    doc.extend(['## 成本',tab(['运行','阶段','来源×普通起点或筛查起点','实际分支路线','环境步'],rows),f"主训练 {w['seconds']:.2f} 秒，共 {w['waves']} 波，检查点 {w['checkpoints']}。主试验为全部计费环境步；干预部分仅列独立重走至终局的四格实验去重路线成本，此外有走到三拍筛查的单独前缀开销，未冒充全部成本。"])
    rows=[]
    for k in 'UT':
        for ar in ('contrast','uniform'):
            z=c(k+'_purchases_'+ar);y=c(k+'_trial_pairs_'+ar+'_all');rows.append([k,ar,z['n'],z['steps'],z['random'],z['targeted'],z['fallback'],z['gain'],z['harm'],y['n'],y['supports'],y['refutes'],y['tie']])
    doc+=['## 哪些提问真正付费做了',tab(['历史','方法','实际另走根','花费步','随机','刻意凑条件两侧','剩余额度随机','试出补救','试出损害','结果前匹成对','支持方向','方向相反','无净差'],rows)]
    rows=[]
    for k in 'UT':
        z=c(k+'_change_question');g=c(k+'_generations_contrast');u0=c(k+'_scope_contrast');rows.append([k,z['actual'],z['changed'],z['supports'],z['refutes'],z['tied'],g['changed'],g['after_refutation'],u0['final_cards'],u0['both_tested'],u0['net_direction_confirmed'],u0['net_direction_reversed']])
    doc+=['## 旧反馈是否真的改变新问题',tab(['历史','实际定向动作对（排除首波）','删去上一波更新后不会问的对','其中支持','其中反对','其中相同','重提时改变条件或方向','旧条件此前曾被反例否定至少一次','最终条件','亲试过两侧','实试成对支持多于反对','实试反对多于支持'],rows),'此处删除只对生成下一次提问的状态作回算，同一公开输入、随机数、余额；不是额外实际运行。最后的条件限于已有相反亲历的目标×动作。']
    rows=[]
    for k in 'UT':
        for ar in ('current','retained387','fixed387','pooled','present','uniform','contrast'):
            z=c(k+'_blind_'+ar);r=c(k+'_retained_'+ar);rows.append([k,ar,z['actions'],z['gain'],z['harm'],z['net'],int(s['accepted'][k+'_'+ar]),r['gain'],r['harm'],r['net']])
        z=c(k+'_flip');rows.append([k,'调换两侧亲试证据（诊断）',z['actions'],z['gain'],z['harm'],z['net'],'不参与','—','—','—'])
    doc+=['## 新普通根：完整候选与按独立整套试用留用后的实际结果',tab(['历史','方法','候选动作','补救','损害','净数','允许留用来源数','留用后补救','留用后损害','留用后净数'],rows),'current 为实际 V385，fixed387 为原 V387 主动候选，retained387 为原始独立试用留用组合。pooled/present 都用与 contrast 完全相同的本轮付费试错，uniform 自己有相同步预算。']
    rows=[]
    for k in 'UT':
        for key0,nm in [('trial_pairs_contrast_deliberate','训练：刻意凑两侧'),('held_duos_contrast','冻结：主动训练的过去条件'),('held_duos_present','冻结：同批训练的当下条件'),('held_duos_uniform','冻结：均匀训练的过去条件'),('exact','跨四冻结批：精确相同当前 X')]:
            z=c(k+'_'+key0);rows.append([k,nm,z['n'],z['supports'],z['refutes'],z['tie'],z['net'],div(z['pred_sum'],z['n']),div(z['net'],z['n']),div(z['err'],z['n']),div(z['other_err'],z['n'])])
    doc+=['## 条件两侧：模型声称有利的一侧，在新局面是否真的更有利？',tab(['历史','验证','对数','支持','相反','相同','相减净差和','模型预测均差','真实均差','对差误差 MSE','同经验不分条件 MSE'],rows),'不同动作和来源的成对数不等于独立种子数；两种条件的试题不全相同，误差应在自己同一道题上与 pooled 比。精确配对跨四个冻结面板但不跨来源/目标/请求。'])
    rows=[]
    for k in 'UT':
        for i,b in zip(src,by):
            z=b['counts'];rr=lambda n:z[k+'_blind_'+n]['net'];rows.append([k,i,z[k+'_clock_600']['net'],z[k+'_clock_1200']['net'],rr('contrast'),rr('uniform'),rr('present'),rr('pooled'),rr('current')])
    doc+=['## 八来源与只读时间轨迹',tab(['历史','来源','主动约10分','主动约20分','主动满30分','均匀','同票当下','同票平均','现行'],rows),'同一冻结银行，不按检查点挑结果。'])
    rows=[]
    for k in 'UT':
        for ph,role in (('practice','rand'),('blind','rand'),('blind','learn')):
            z=u(k+'_'+ph+'_'+role);r=u(k+'_'+ph+'_reach');rows.append([k,ph,role,r['sites'],r['mutable'],z['n'],z['steps'],z['early_changed'],z['reach'],z['flip'],z['change_effect'],z['inform'],z['support'],z['refute'],z['change_without_cross'],z['sign_reversal']])
    doc+=['## 独立四格：同一起点改动早期选择，会不会改变补救价值',tab(['历史','阶段','选择哪个早期行为','自然合资格','有可操纵候选','真正问题数','四格逻辑完整步','早期执行确实变','两条都到第三步','跨到另一条件','早期选择改变补救 Y','兼具翻转与改变','符合猜想','与猜想相反','未翻转但 Y 变','补救与伤害直接反转'],rows),'四格各自实走：原/替代早期请求 × 保持/同一晚期修正；中间提交的动作固定，实际执行不固定。只把能影响未来结果的同根早期请求作为干预，不把观察到的传感量说成唯一原因。随机/学习选择有相同四格机会，实际花费并不保证相同。'])
    rows=[]
    for k in 'UT':
        for i,row in zip(src,bi):
            z=Counter(row['counts'].get(k+'_paired',{}));rows.append([k,i,z['n'],z['different_nomination'],z['only_learn'],z['only_random'],z['net_inform'],z['net_flip'],z['step_difference']])
    doc+=['## 四格冻结期：同一机会下学会选试验 vs 随机',tab(['历史','来源','提问','选了不同早期请求','仅学习能区分','仅随万能区分','可区分数差','条件翻转数差','实际步数差'],rows)]
    with (E/'TABLES.md').open('x',encoding='utf8') as wout:wout.write('\n\n'.join(doc).replace('仅随万能区分','仅随机能区分')+'\n')
if __name__=='__main__':main()
