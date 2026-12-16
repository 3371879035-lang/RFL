"""Render measurements without ranking checkpoint candidates by held score."""
from pathlib import Path
import argparse,json
E=Path(__file__).resolve().parent
def get(p):return json.loads(p.read_bytes())
def sig(n):return f'{n:+d}'
def f(n):return f'{n:.5f}'
def ratio(a,b):return f'{a}/{b}' if b else '—'
def mean(z,a):return f(z[a]/z['n']) if z['n'] else '—'
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--wire',action='store_true');w=pa.parse_args().wire;main=E/('wire1' if w else 'run1');trans=E/('transfer_wire1' if w else 'transfer1');snap=E/('snap_wire2' if w else 'snap2');bind=E/('binding_wire1' if w else 'binding1');tgt=main/'report'/'TABLES.md' if w else E/'TABLES.md'
    A=get(main/'report'/'summary.json');C=get(snap/'summary.json');T=get(trans/'report'/'summary.json');B=get(bind/'summary.json');cfg=get(main/'start.json')['cfg'];end=A['main'];lines=['# V390｜真实分组、试错成本与新局面复验','正负号是同根保持为基准的补救数减新增损害数，并非比赛分或失败总数。U/T 是相同八个控制器来源（接线样例只有一个）的两种既有训练历史，不能加成两倍独立来源。所有主要比较在各自同一自然机会集合内配对。']
    def title(t):lines.extend(['','## '+t,''])
    def table(h,rows):
        lines.extend(['|'+'|'.join(h)+'|','|'+'|'.join(['---']*len(h))+'|']);lines.extend('|'+'|'.join(map(str,row))+'|' for row in rows)
    def data(d,k):return d[k]
    title('真实普通行动：完整修正与保持都亲自执行');lines.append('观察到的自然晚期机会并非所有筛查起点；验收块试用一次之后才冻结整套是否保留。表内分列补救／损害／净数。')
    modes=('inc389','previous389','retained387','active','uniform','global','equal','scalar','checked_active','checked_uniform','checked_global','checked_equal','checked_scalar','selected')
    def fmt(a):return f"{a['better']}/{a['worse']}/{sig(a['net'])}"
    table(['决策','U：补救/损害/净','T：补救/损害/净','U/T 实际换动作的机会'],[[u,*[fmt(A['actions']['blind/'+k+'/'+u]) for k in ('U','T')],'/'.join(str(A['actions']['blind/'+k+'/'+u]['acting']) for k in ('U','T'))] for u in modes])
    lines.append('active 主动提问；uniform 同步数预算随机练习；global 同批主动经验但推断不读情景记忆；equal 三个解释等权；scalar 共享表征和数据，直接学净效果（不是纯 RL）；checked 为在真实实践中学出是否接纳新建议；selected 为在独立试用块胜过现行且大于零才采用。')
    src=[get(main/'report'/f'source_{i}.json') for i in cfg['sources']]
    table(['来源','U 现行→直接→实试择信→整套择留','T 现行→直接→实试择信→整套择留','试用选中 U/T'],[[v['i'],*[' → '.join(sig(v['actions']['blind/'+k+'/'+a]['net']) for a in ('inc389','active','checked_active','selected')) for k in ('U','T')],'/'.join('是' if v['adopt'][k] else '否' for k in ('U','T'))] for v in src])
    table(['方法相对右方','历史','行动不同','更好/更坏/同果','净差'],[[a,k,z['changes'],f"{z['better']}/{z['worse']}/{z['equal']}",sig(z['net'])] for k in ('U','T') for a in ('active>uniform','active>global','active>equal','active>scalar','checked_active>checked_uniform','checked_active>checked_global','checked_active>inc389','checked_active>active') for z in [A['compares']['blind/'+k+'/'+a]]])
    title('同一批随机四路实试上，解释是否说得通');lines.append('每项先预测，再比较两个早期做法各自的真实保持 B 与修正 Z。损失小为好；方向只在真实净作用改变时计对，不给全猜不变者虚高准确率。可预测数另列于分母；训练来源不因两条路径翻倍。')
    table(['历史','读法（同主动模型的专家或直接预测头）','题数','保持 Brier','修正 Brier','联合负对数似然','净效果差 MSE','变向猜对/真变化'],[[k,u,z['n'],*[mean(z,a) if a in z else '—' for a in ('keep_brier','repair_brier','joint_nll','delta_sse')],ratio(z['correct_direction'],z['changed'])] for k in ('U','T') for u in ('calibrated','global','near','wide','equal','constant','scalar','uniform 单独学习') for z in [A['forecast']['blind/'+k+('/uniform/audit/calibrated' if u=='uniform 单独学习' else '/active/audit/'+u)]]])
    title('问题是否由反馈改变、每个问题付了多少');table(['阶段','历史/选题方法','题数','真改变作用','仅保持变/仅修正变/两端变','方向翻转','终局环境步+预览步','每千步作用变化数'],[[ph,k+'/'+u,z['n'],z['changed'],f"{z['keep_only']}/{z['repair_only']}/{z['both']}",z['reversed'],f"{z['logical_terminal']}+{z['preview']}",f(1000*z['changed']/max(1,z['logical_terminal']+z['preview']))] for ph in ('practice','blind') for k in ('U','T') for u in (('active','uniform') if ph=='practice' else ('active','neutral_query','uniform','audit')) for z in [A['questions'][ph+'/'+k+'/'+u]]])
    zz=end['totals']['practice'];table(['历史/方法','可用步数','实付选题预算','其中预览','普通实试另付逻辑步','主动票不在等权选择单'],[[k+'/'+u,z['available'],z['paid'],zz[k+'_'+u+'_preview'],zz[k+'_'+u+'_ordinary_logical_steps'],A['questions']['practice/'+k+'/active']['diff_neutral'] if u=='active' else '—'] for k in ('U','T') for u in ('active','uniform') for z in [A['spend'][k+'/'+u]]])
    lines.append(f"训练用时 {end['train_seconds']:.2f}s，{end['waves']} 波。主执行（练习/试用/盲测合计）去重的完整原生路线 {A['physical']['physical_routes']:,}，对应 {A['physical']['physical_steps']:,} 终局路线步，未并入另外计费的预览与共同上游。")
    title('同一新局面上看训练时间，不取盲测最高点');stamps=get(snap/'start.json')['stamps']
    table(['训练位置','历史','直接净/实试择信净','随机题作用差 MSE','联合负对数似然','局部方向猜对/真改变'],[[a,k,'/'.join(sig(C['scores'][k+'/'+a+'/'+r]['net']) for r in ('raw','checked')),mean(z,'delta_sse'),mean(z,'joint_nll'),ratio(z['correct_direction'],z['changed'])] for a in stamps for k in ('U','T') for z in [C['forecast'][k+'/'+a]]])
    title('只移除两端结局的依赖，保留两个边际分布');table(['历史/推断','普通行动净数','联合负对数似然','净效果差 MSE','方向猜对/真改变'],[[k+'/'+a,sig(C['scores'][k+('/frozen/raw' if a=='frozen' else '/decor')]['net']),mean(z,'joint_nll'),mean(z,'delta_sse'),ratio(z['correct_direction'],z['changed'])] for k in ('U','T') for a in ('frozen','decor') for z in [C['forecast'][k+'/'+a]]])
    title('同样两条事实，拿掉“哪个局面发生哪一个”的标记');lines.append('两个可信度读法共享已经正确学过的表征和经历，不是把整个网络的历史拆散。比较只针对可信度更新额外需要多少情境对应。')
    table(['历史/读法','直接/实试择信净','效果差 MSE','联合负对数似然','只变保持判断对/总','只变修正判断对/总'],[[k+'/'+m,'/'.join(sig(B['scores'][k+'/'+m+'/'+r]['net']) for r in ('raw','checked')),mean(z,'delta_sse'),mean(z,'joint_nll'),ratio(q['keep_ok'],q['keep_n']),ratio(q['repair_ok'],q['repair_n'])] for k in ('U','T') for m in ('bound','bag') for z in [B['forecast'][k+'/'+m]] for q in [B['local'][k+'/'+m]]])
    title('外推到不同自然起点，结果真的跟着历史走吗？');lines.append('每一个历史锚点的两侧都是真实试过且效果不同的做法。在另一对自然局面分别实走相同补救和保持；同号并不等于证明相同成因。near 和 judged 用同一组历史对照，同一锚点的两种提问可重叠。')
    table(['历史/选择新局面','历史对照数','方向重现/反向/消失','两侧效果精确重现','不借单例/照抄/恒权/按条件 MSE'],[[k+'/'+u,z['n'],f"{z['carry']}/{z['reverse']}/{z['tie']}",z['exact'],' / '.join(mean(q,v+'_sse') for v in ('none','copy','constant','context'))] for k in ('U','T') for u in ('near','judged') for z in [T['pairs']['blind/'+k+'/'+u]] for q in [T['cases']['blind/'+k+'/'+u]]])
    table(['普通决策读法','U','T'],[[u,*[fmt(T['actions']['blind/'+k+'/'+u]) for k in ('U','T')]] for u in ('base','copy','constant','context','selected')])
    lines.append('此处 base 是 checked_active，不是主实验的 selected；若单例改了原始 argmax，三种借用法都直接试新动作。这里没有把有害的直接采纳冒充成原可信度策略的效果。')
    table(['历史','可用的真实反例锚点','整套试用留下的新借用法/来源','自然机会有匹配/全部','平均实际借用权重（有效动作）','新两处更符合/较不符合/同'],[[k,T['anchors'][k],ratio(T['adopt'][k],len(src)),ratio(z['covered'],z['eligible']),f(z['ordinary_weight']/max(1,z['case_action_options'])),f"{z['judged_more_aligned']}/{z['judged_less_aligned']}/{z['judged_tied']}"] for k in ('U','T') for z in [T['selectors']['blind/'+k]]])
    lines.append('原始机器可读报告：[主训练/回执读回](run1/report/summary.json)、[自然历史外推](transfer1/report/summary.json)、[时间与两端依赖](snap2/summary.json)、[反馈对应消融](binding1/summary.json)。')
    with tgt.open('x',encoding='utf8') as h:h.write('\n'.join(lines)+'\n')
if __name__=='__main__':main()
