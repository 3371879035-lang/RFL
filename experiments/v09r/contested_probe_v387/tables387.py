"""Render the complete finite paired evidence, without trying to choose a winning checkpoint or group."""
from pathlib import Path
import json
E=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def table(head,rows):
    return '\n'.join('| '+' | '.join(str(s) for s in l)+' |' for l in [head,['---']*len(head),*rows])
def main():
    p=E/'run1';q=E/'yrun1';a=read(p/'report/summary.json');b=read(q/'report/summary.json');c=a['counts'];v=b['counts'];matches=read(p/'applicability/summary.json')['counts'];te=read(p/'train_end.json');sources=read(p/'start.json')['cfg']['sources'];by=[read(p/'report'/f'{i}.json') for i in sources];byy=[read(q/'report'/f'{i}.json') for i in sources];K=('U','T');doc=['# V387 实测明细（八来源配对）','U/T 是同八个控制器的随机／定向继承经历。表内原始补救、损害、相减净数均相对同根保持父策略。普通冻结任务不做新学习；流程读回使用真实路线。']
    rows=[]
    for label,p0 in [('主试验',a),('同经验过程对照',b)]:
        for ph,z in p0['physical'].items():rows.append([label,ph,z['opened'],z['routes'],z['steps']])
    doc.extend(['## 物理开销',table(['运行','阶段','普通起点','其内实际分支数','全部环境步'],rows),f"训练 O={te['waves']} 波，共 {te['seconds']:.2f} 秒；10/20 分钟记录点：{te['checkpoints']}。起点只算一次，不把两种历史、不同行动或检查点算独立重复。"])
    rows=[]
    for h in K:
        for r in ('uniform','hard','inquire'):
            z=c[h+'_queries_'+r+'_all'];t=c[h+'_queries_'+r+'_targeted'];bb=c[h+'_queries_'+r+'_target_both_keep'];rows.append([h,r,z['n'],z['paid'],z['steps'],z['inform'],z['roots_gain'],z['roots_harm'],t['n'],bb['n'],bb['roots_gain']])
    doc.extend(['## 实际买了什么',table(['历史','选试验','比较根数','另走的动作','付费实走步','两做法净值不同','找到补救的根','发现损害的根','定向所占','其间当下两头都想保持','其中有补救'],rows)])
    rows=[]
    for r in ('current','relative386','narrow386','before_practice','uniform','hard','inquire','direct','mediated','fixed_mix'):
        for h in K:
            z=c[h+'_blind_'+r];held=c[h+'_deployed_'+r];common=c[h+'_from_common_keep_'+r];rows.append([h,r,z['actions'],z['gain'],z['harm'],z['net'],common['gain'],common['harm'],int(a['accepted'][h+'_'+r]),held['gain'],held['harm'],held['net']])
    doc.extend(['## 主试验：相同的新普通任务',table(['历史','方法','候选行动','候选补救','候选损害','候选净数','旧两头保持：补救','同子集损害','获独立试用留用的来源数','留用后补救','留用后损害','留用后净数'],rows)])
    rows=[]
    for h in K:
        for r in ('uniform','hard','inquire'):
            vals=[c[h+'_time_'+r+'_'+stamp]['net'] for stamp in ('600','1200')]+[c[h+'_blind_'+r]['net']];rows.append([h,r,*vals])
    doc.extend(['## 同一份未用于训练的面板上读取时间轨迹（不选最好时刻）',table(['历史','方法','约10分钟','约20分钟','满30分钟'],rows)])
    rows=[]
    for h in K:
        z=c[h+'_proposal_shift']
        for l in ('surprising','expected'):
            u=c[h+'_deletion_'+l];rows.append([h,l,z['published'],z['not_in_stale'],z['real_changed_queries_gain'],z['real_changed_queries_harm'],u['different'],u['gain'],u['harm'],u['net'],u['probe_new_from_full']])
    doc.extend(['## 单条反馈可否改变以后',table(['历史','删去的末波实试','跨波真实定向提问','其中更新前不会这样问','这些新问题找到补救','发现损害','删一条后盲行动改变','完整较好局','完整较差局','净差','对下一批假设问题的新增数'],rows),'前四个计数为整个实践期，重复列便于同表阅读；删除只在最后一波进行，不把回算问题当作实际另走。'])
    rows=[]
    for h in K:
        for r in ('aligned','score_only','mispaired','current'):
            z=v[h+'_blind_'+r];u=v[h+'_used_'+r];loss=v.get(h+'_effects_'+r);rows.append([h,r,z['actions'],z['gain'],z['harm'],z['net'],int(b['accepted'][h+'_'+r]),u['net'],'—' if loss is None else f"{loss['mse_sum']/loss['n']:.5f}"])
    doc.extend(['## 387Y：完全相同的真实训练经历，全新的试用和冻结任务',table(['历史','训练时能获得什么','候选行动','补救','损害','净数','留用来源','留用净数','全部合法对比净效应预测 MSE'],rows),'aligned=过程信号返回给实际产生它的局面；score_only=相同已试结果但不读新增过程信号；mispaired=同动作和同净效应内打乱完整过程向量，保持边际，明示对照、不留用；current=现行 V385。'])
    for h in K:
        z=v[h+'_practice'];doc.append(f"{h}：共用 {z['queries']} 个已付费对比，{z['tickets']} 条另走动作，{z['steps']} 步。错配时移动 {z['nontrivial_permutation']} 条，其中 {z['changed_vector']} 条实际公开向量不同；按错配模型当时选的标志，变值 {z['changed_current_marker']} 条。")
    rows=[]
    for h in K:
        for i,(j,k) in enumerate(zip(by,byy)):
            a0=j['counts'];b0=k['counts'];h0=h+'_blind_';rows.append([h,i,*[a0[h0+r]['net'] for r in ('inquire','hard','uniform','current')],*[b0[h0+r]['net'] for r in ('aligned','score_only','mispaired','current')]])
    doc.extend(['## 来源间差异（原候选净数；两套面板不能跨列直接相减）',table(['历史','来源','主：主动','主：硬分歧','主：均匀','主：现行','独立：过程','独立：仅净结果','独立：错配','独立：现行'],rows)])
    rows=[]
    for h in K:
        for label in ('A','B'):
            u=matches[h+label+'_overall'];rows.append([h,label,u['rescuable_roots'],u['rescuable_matching'],u['rescuable_with_old_or_fresh_positive'],u['rescuable_with_fresh_match'],u['rescuable_with_fresh_positive'],u['chosen_after_rescue'],u['chosen_after_rescue_gain'],u['chosen_after_rescue_harm']])
    doc.extend(['## 历史适用性：精确相同公开特征和动作并非环境全状态',table(['历史','面板','存在补救的根','有一个补救动作此前试过','有一个补救动作此前也有效','本轮确曾试过一个有效选项','本轮曾证实过一个有效选项','候选重用旧补救','其中再补救','其中实际损害'],rows),'匹配单位是同来源同历史的(公开向量,第三步请求)，包括初始档案或本轮真实额外动作。不命中不等于没有相似经验；不能从冲突断言具体因果或必然随机。'])
    with (E/'TABLES.md').open('x',encoding='utf8') as f:f.write('\n\n'.join(doc)+'\n')
if __name__=='__main__':main()
