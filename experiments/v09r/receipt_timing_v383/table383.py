from pathlib import Path
import json,argparse
E=Path(__file__).resolve().parent;js=lambda q:json.loads(q.read_bytes());K='UT'
N=dict(now='现在改一次，不再补改',plan='等到第三拍，按事先指令',state='等到第三拍，按实际公开状态',receipt='等待，看状态和真实执行回执',timing='根据历次实测决定现在改、等或保持',same_timing_plan='完全同样的时机，但等待时执行预案',structural='不同做法相同，只用内部估值选时机')
def summarize(root):
    a=js(root/'report/summary.json');c=a['counts'];cfg=js(root/'start.json')['cfg'];ss=cfg['sources'];S=len(ss);src=[js(root/'report'/f'{i}.json') for i in ss];lines=[]
    put=lines.append;uv=lambda fn:' / '.join(str(fn(k)) for k in K)
    put('# V383｜实际执行、时机与整套实践验证');put('');put('U / T 顺序不变：此前随机练习 / 按预计复用价值练习的两种继承。是相同来源的两种起点，不是两倍样本。以下净数每根任务最多补回一个目标而不损失既有成果（+1），损失原有任一成果（−1），否则 0。基准是本来源实际留用的 V382；所有方法保留和支付它原有的全部信息查询。');put('')
    put('|阶段|普通起点|研究时机|完整分支轨迹数|原任务未用的前缀步|环境总步|');put('|---|---:|---:|---:|---:|---:|')
    for p,h in [('practice','学习'),('trial','整套试用'),('blind','冻结测量')]:
        v=a['physical'][p];put('|'+h+'|'+'|'.join(str(v[z]) for z in ('opened','eligible','routes','discarded_prefix_steps','steps'))+'|')
    put('');put(f"训练 {a['seconds']:.3f} 秒，完成 {a['waves']} 波；包含真实环境、拟合及存储，非纯梯度时间。对照共享同一批真实实践；同根同请求的分支物理去重。冻结测量中穷尽的路线不喂给行为策略。");put('')
    put('|学习期开销与行为 | U | T |');put('|---|---:|---:|')
    for name,desc in [('tickets','前瞻抽取的成对练习站点'),('local_distinct_ticket_routes','这些票上每起点、每继承的不同完整请求路径（含基准）'),('extra_steps','票上的额外请求路径实际步数（不含基准）'),('extra_good','额外练习路径补回目标且不丢原成果的次数'),('extra_bad','额外练习路径损失原有成果的次数'),('post_terminal_feedback_flipped_next_timing','固定当时其余学习器，换回上一次时机系数会选不同的时机')]:
        put('|'+desc+'|'+'|'.join(str(c[k+'_learn'][name]) for k in K)+'|')
    put('');put('## 事先提出的整套方案');put('');put('一次独立试用，只有相对该来源旧行为净数严格为正才留用；未留用来源继续用旧行为。对原有收费没有返还或新增。');put('')
    put('|方案|候选补救 / 损害 U|候选补救 / 损害 T|候选净数 U/T|整套留用来源 U/T|留用净数 U/T|留用实际执行整条路径不同 U/T|');put('|---|---:|---:|---:|---:|---:|---:|')
    for r,desc in N.items():
        raw=lambda k:c[k+'_blind_'+r];kept=lambda k:c[k+'_kept_'+r];put('|'+desc+'|'+'|'.join([f"{raw(k)['good']} / {raw(k)['bad']}" for k in K]+[uv(lambda k:raw(k)['net']),uv(lambda k:f"{a['accepted'][k+'_'+r]}/{S}"),uv(lambda k:kept(k)['net']),uv(lambda k:kept(k)['executed_path_changed'])])+'|')
    put('');put('## 只改变哪一件事？同根行动对照（未经过整套筛选的候选）');put('');put('|比较 A − B|毛净差 U/T|真正结局较好 U/T|真正结局较坏 U/T|请求程序不同 U/T|执行首次在第三拍不同 U/T|请求不同但整条执行相同 U/T|');put('|---|---:|---:|---:|---:|---:|---:|')
    pairs=[('state','plan','看到实际下一状态 vs 预先写好指令'),('receipt','state','再看真正执行回执 vs 只看实际状态'),('receipt','plan','看到实际状态和回执 vs 预写指令'),('timing','same_timing_plan','同一个时机，等待后反应 vs 预写指令'),('timing','structural','用历次实测选时机 vs 只用内部估值'),('timing','now','自主选时机 vs 都在第二拍决定'),('timing','base','自主选时机 vs 留用的 V382')]
    for u,v,desc in pairs:
        pp=lambda k:c[k+'_'+u+'_vs_'+v];put('|'+desc+'|'+'|'.join(uv(lambda k:pp(k).get(attr,0)) for attr in ('net','good','bad','program_change','first_t3','same_execution'))+'|')
    put('');put('## 三套旧应对没救回，新的时机能否补救？');put('');put('|实测条件|U|T|');put('|---|---:|---:|')
    for key,desc in [('base_fail','V382 实际行为目标未成'),('old_can','其中，旧三个程序至少一个能补救'),('old_stuck','旧三个程序都不能补救'),('old_stuck_new_now_can','在旧三者都不能补救的案例中，改第二拍请求有解'),('old_stuck_new_late_can','同一集合，维持第二拍后改第三拍请求有解'),('old_stuck_either','上述两者至少一种有解（去重）'),('only_third','旧三者和第二拍所有请求均不能补救，第三拍可以'),('timing_found_new','自主选时机候选实际找回旧三者找不回的案例'),('timing_found_third','自主选时机候选实际找回只能第三拍补救的案例'),('receipt_found_third','总是等到第三拍看真实状态和回执的候选找回此类案例'),('still_no_rescue','旧三者及这次全部新增请求均无法无损补救')]:
        put('|'+desc+'|'+'|'.join(str(c[k+'_scope'].get(key,0)) for k in K)+'|')
    put('');put('“有解”是环境真实跑通、但依赖看过结果的有限菜单上界；不是学习器自行识别了所有这些情况，也不排除别的时机或动作能救回其余案例。');put('')
    put('|当前条件与校准 | U | T |');put('|---|---:|---:|')
    for key,desc in [('n','实际适用站点'),('live','按 V382 第二拍后仍能到第三拍'),('base_submit_diff_executed','基准第二拍提交和当拍真实执行不一致'),('inferred_execution_correct','仅根据第二拍上下文和下一公开状态预测第二拍执行，判对数'),('when_keep','事前选保持'),('when_now','事前选现在'),('when_wait','事前选等待'),('empirical_gate_changed','用实测而非只信内部估值时的时机改变数'),('now_choice_known_noop','选现在但已知立即请求等于保持'),('wait_then_no_request','选等待但到时不提出额外请求')]:
        put('|'+desc+'|'+'|'.join(str(c[k+'_scope'][key]) for k in K)+'|')
    for r in ('plan','state','receipt'):put('|第三拍全部四个请求的均方误差：'+N[r]+'|'+'|'.join(f"{c[k+'_scope'][r+'_sqerr']/(4*c[k+'_scope']['n']):.6f}" for k in K)+'|')
    put('');put('### 各来源：自主选时候选冻结净数、独立试用净数与实际留用');put('');put('|来源|U 试用 / 冻结候选 / 留用|T 试用 / 冻结候选 / 留用|');put('|---|---|---|')
    for ss0 in src:put('|'+str(ss0['source'])+'|'+'|'.join(f"{ss0['counts'][k+'_trial_timing']['net']} / {ss0['counts'][k+'_blind_timing']['net']} / {('是' if ss0['adopt'][k+'_timing'] else '否')}" for k in K)+'|')
    put('');put('原始可审阅记录：[机器汇总](report/summary.json)、各来源同目录的实例根号及实际各请求后果。这里是有限调度模拟和一个编辑机会，不是首次学习任何问题都能自行找出原因的证明。')
    with (root/'TABLES.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='run1');a=p.parse_args();summarize(E/a.root)
