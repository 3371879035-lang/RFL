from pathlib import Path
import json
E=Path(__file__).resolve().parent
def js(p):return json.loads(p.read_bytes())
def table():
    r=E/'run1';a=js(r/'report'/'summary.json');c=a['counts'];ac=a['accepted'];f=js(r/'train_end.json');phys=a['physical']
    fmt=lambda z:f'{z:,}';pair=lambda dic,field,n: ' / '.join(fmt(c[k+'_'+dic+field][n]) for k in ['U','T'])
    out=['# V384｜同预算检验原本想保持的行动','',f"真实成对实践 {f['seconds']:.3f} 秒，{f['waves']} 波。U / T 为八个相同来源分别继承的随机／定向练习史，不是十六个独立种子。整个实验共核对 {fmt(a['verified_roots'])} 个来源-任务。除已实走并选入练习的路线外，不把未选分支透露给学习器。",'','|阶段|普通任务起点|上游选中|实走完整分支|环境步|','|---|---:|---:|---:|---:|']
    for p,x in phys.items():out.append('|'+p+'|'+ '|'.join(fmt(x[n]) for n in ('opened','upstream_sites','routes','steps'))+'|')
    out+=['','## 试错本身的开销','同样的普通起点和配额；每波给两个方法各 260 个额外环境步，试完按实际的整条路径收费。未用完的余额不算消耗；相同路径物理去重、逻辑开销各付各的。普通练习也能选择该试什么动作，仅在何处试采用随机抽取。','', '|继承与选局面方法|获得步数|实付步数|完成成对试验|候选不同于原计划采用的动作|试验前打算保持|试出补救|试出损害|试验申请与保持走出不同实际动作序列|J>0 的票|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in 'UT':
        for v in ('uniform','focus'):
            x=c[k+'_practice_'+v];out.append('|'+k+' '+v+'|'+ '|'.join(fmt(x[n]) for n in ('deposited','spent','n','nonbehavioral','initially_keep','g','b','changed_path','positive_J'))+'|')
    out+=['','## 新普通任务冻结实测','条件净数：相对同来源实际留用的 V383，补回指定目标且不损失已有成果 +1，损失已有任一成果 −1，其他 0；不是正确率。现行方案原有改动都保留，只在本来会保持时有新的一次替代。','', '|候选|未筛选候选：补救 U/T|未筛选候选：损害 U/T|候选净数 U/T|实际提交新动作 U/T|实际执行路径改变 U/T|试用后留用的来源 U/T|保留决策后的净数 U/T|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in ('history','uniform','focus','focus_pre','focus_post'):
        out.append('|'+v+'|'+ '|'.join([pair('blind_',v,n) for n in ('g','b','net','changed_request','changed_path')]+[str(ac['U_'+v])+' / '+str(ac['T_'+v]),pair('retained_',v,'net')])+'|')
    out+=['','history：只用旧练习；uniform / focus：等额普通／定向成对试验；focus_pre / focus_post：用同一批定向试验，只信早先信息的解释／也看实际到达情况的条件解释。三者在第三拍用同一合法菜单，pre 知道该机会可用，不是第二拍提前执行。','', '|同根比较 A − B|净差 U/T|较好的任务 U/T|较差的任务 U/T|建议不同 U/T|整套独立试用后净差 U/T|','|---|---:|---:|---:|---:|---:|']
    for q in ('focus_uniform','focus_history','uniform_history','focus_focus_pre','focus_focus_post'):out.append('|'+q+'|'+ '|'.join(pair('diff_',q,n) for n in ('net','g','b','changed_request','retained_net'))+'|')
    out+=['','## 看见了什么、有多少实际补救机会','', '|条件|U|T|','|---|---:|---:|']
    for n in ('n','baseline_met','rescuable','harm_possible','both'):out.append('|'+n+'|'+ '|'.join(fmt(c[k+'_menu'][n]) for k in 'UT')+'|')
    out+=['','|方法|有解且采取补救 U/T|有解仍保持 U/T|有解但换错动作 U/T|','|---|---:|---:|---:|']
    for v in ('history','uniform','focus'):out.append('|'+v+'|'+ '|'.join(pair('menu_',v,n) for n in ('rescued','kept_despite_rescue','wrong_change_despite_rescue'))+'|')
    out+=['','## 反馈究竟修改了什么','相同的结构和叶后果统计固定，只拿掉本轮新实践中专门比较两种解释的证据；重新选择动作并在已实走的对应分支上读出后果。是模型内部可复核的干预，不是重新训练或另一套获准部署的策略。','', '|方法|本轮新比较证据 U/T|新证据驱动选择改变 U/T|这些改变的净差 U/T|冻结选择可被至少一条本轮单一事实翻转 U/T|','|---|---:|---:|---:|---:|']
    for v in ('uniform','focus'):out.append('|'+v+'|'+ '|'.join([pair('learning_',v,'fresh_witnesses')]+[pair('fresh_witness_',v,n) for n in ('action_shift','net','single_sensitive')])+'|')
    out+=['','|同一批冻结任务上的训练前缀|uniform 净数 U/T|focus 净数 U/T|','|---|---:|---:|']
    for s,x in f.get('checkpoints',{}).items():out.append(f"|{x['seconds']:.1f} 秒，第 {x['waves']} 波|"+'|'.join(pair('time_',v+'_'+s,'net') for v in ('uniform','focus'))+'|')
    out.append(f"|{f['seconds']:.1f} 秒，第 {f['waves']} 波|"+'|'.join(pair('blind_',v,'net') for v in ('uniform','focus'))+'|')
    out+=['','|来源|定向−普通的候选净差 U|定向−普通的候选净差 T|','|---|---:|---:|']
    for i in range(8):
        cc=js(r/'report'/f'{i}.json')['counts'];out.append(f'|{i}|'+ '|'.join(str(cc[k+'_diff_focus_uniform']['net']) for k in 'UT')+'|')
    out+=['','候选采用独立试用中严格正净数才留用。环境步／动作／波次数均不是新独立统计单位。旧历史、取得的普通回合及试错失败都保留，未声称普遍收益或现行强化学习基线优胜。']
    with (r/'TABLES.md').open('x',encoding='utf8') as f1:f1.write('\n'.join(out)+'\n')
if __name__=='__main__':table()
