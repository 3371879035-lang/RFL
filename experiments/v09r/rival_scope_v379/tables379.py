from pathlib import Path
import json,argparse
E=Path(__file__).resolve().parent
def rd(p):return json.loads(p.read_bytes())
def sign(a):return f'{a:+.0f}' if a else '0'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');r=E/ap.parse_args().root;rp=r/'report';s=rd(rp/'summary.json');c=s['counts'];src=rd(rp/'by_source.json');w=rd(rp/'witness.json')['counts'];rs=rd(rp/'rescue.json')['counts'];tm=rd(r/'train_end.json');ph=s['physical'];kk=('U','T');arm=('ordinary','failure_uniform','failure_duel')
    names={'parent':'真实留用父策略','keep':'晚期始终保持','ordinary':'普通定额试错','failure_uniform':'失败重放＋随机试','failure_duel':'失败重放＋分歧试','rank2':'始终改用原排序第二','rank3':'始终改用原排序第三'}
    o=['# V379｜独立重建的主要数表','',f"8 个既有训练来源（接线用例例外）。计时 {tm['elapsed']:.1f} 秒，{s['waves']} 轮。普通父策略真实运行／额外配对训练共开启 {ph['training']['opened']:,} 项，{ph['training']['steps']:,} 环境步；其后独立整案试用 {ph['trial']['opened']:,} 项，最终冻结 {ph['blind']['opened']:,} 项（{ph['blind']['eligible']:,} 个有晚期决策机会）。U/T 是相同任务的两种继承历史，不宜把样本量加倍。",'',
    '## 行为结果','', '净值相对同一早期程序、晚期保持不额外改变的共同基准。新增正例指相同任务上的继承父策略不具备正收益而新行动获得了正收益；误改原正例是相反方向。相对父策略净差也计入从损害改为不中不坏等变化，不等于新增正例之数。','',
    '|实际使用的策略|U 净值（相对父）|U 新增正／误改旧正|T 净值（相对父）|T 新增正／误改旧正|','|---|---:|---:|---:|---:|']
    for a in ('keep','parent',*arm,'rank2','rank3'):
        row=[names[a]]
        for k in kk:
            z=c[k+'/blind/'+a];row += [f"{sign(z['net'])}（{sign(z['net_vs_parent'])}）",f"{z['new_positives']}/{z['lost_parent_positive']}"]
        o.append('|'+'|'.join(row)+'|')
    o+=['','|起点/方式|独立试用采用数|测试时实际替换父动作|若不经整案留用：该候选净值|八来源留用策略各自相对父的净差|','|---|---:|---:|---:|---|']
    for k in kk:
        for a in arm:
            b=c[k+'/blind/'+a];j=c[k+'/blind/'+a+'_joined'];dec=c[k+'/trial/'+a]
            arr=[src[str(i)][k+'/blind/'+a]['net_vs_parent'] for i in sorted(map(int,src))]
            o.append(f"|{k}/{names[a]}|{dec['adopted']}/{dec['tests']}|{b['changes']}|{sign(j['net'])}|"+'、'.join(map(sign,arr))+'|')
    o+=['','## 可检验的判断，以及被实践改变的行动','']
    for k in kk:
        sh=c[k+'/inquiry'];mod=c[k+'/moderator'];p=c[k+'/possible'];rs0=rs[k+'/all'];cb=w[k+'/candidate/without_batch'];co=w[k+'/candidate/without_one'];cg=w[k+'/after_trial/without_one']
        o+= [f"**{k}**：父策略未得正净收益而两个替代至少一个真能获得正净收益的有 {p['receivable']:,} 例。父策略真实没完成当前目标有 {rs0['F']:,} 例，在完整当拍菜单里 {rs0.get('safe_goal_repair',0):,} 例能救回目标且保住父终局其他已有成就；不完全相同的两个定义不应混用。",
        f"- 在固定父失败概率、相同新局面和相同抽签下，单独拿掉最新的失败重放，下一张调查票会有 {sh['pairs_changed_by_latest_failure']:,}/{sh['tickets']:,} 张不同，其中同一局面换了另一个替代 {sh['same_site_switch_rival']:,} 张。父失败预报 Brier {mod['brier']/mod['n']:.4f}，训练期常数预报 {mod['constant_brier']/mod['n']:.4f}。",
        f"- 反过来，固定全部普通经历，只替换是否吸收最后一批实际前瞻三联，最终候选相同输入上的动作变了 {cb['changed']:,} 次；新批次带来的亲测净差 {sign(cb['net'])}。只拿掉每来源最后一批中最反驳原预报的一条，候选变了 {co['changed']:,} 次、净差 {sign(co['net'])}；连整案试用也纳入时，动作变了 {cg['changed']:,} 次、净差 {sign(cg['net'])}。这是相对于未用这些收据的同算法，不是相对于父策略。",
        f"- 失败分类：所有请求甚至实际动作都一样 {rs0.get('all_executions_identical',0):,}；实际动作不同但终局都一样 {rs0.get('different_actions_same_terminal',0):,}；终局变却没救回目标 {rs0.get('changed_terminal_other_bit_only',0):,}；能救目标但必损父已有另一项 {rs0.get('goal_repair_only_with_other_loss',0):,}；可无此损失救回 {rs0.get('safe_goal_repair',0):,}。这些说的是这一拍和现有请求，不能倒推早期也无解。",'']
    o+=['|起点/采样|实际诊断三联/前瞻三联|三联逻辑步数合计|同一全菜单净差均方误差：普通／条件混合／自学加权|假定父总会失手／合法条件混合／事后知道父是否失手，单独运行三种未留用提案的净值|','|---|---:|---:|---:|---:|']
    for k in kk:
        for a in arm:
            l=c[k+'/practice/'+a+'/life'];te=c[k+'/practice/'+a+'/test'];err=[];val=[]
            for nm in ('direct','mix','joined'):
                dat=c[k+'/forecast/'+a+'/'+nm];err.append(f"{dat['mse_net']/dat['n']:.4f}")
            for nm in ('assume_failure','mix','hindsight_parent_F'):val.append(sign(c[k+'/blind/'+a+'_'+nm]['net']))
            o.append(f"|{k}/{names[a]}|{l['tickets']:,}/{te['tickets']:,}|{l['logical_steps']+te['logical_steps']:,}|"+'／'.join(err)+'|'+'／'.join(val)+'|')
    o+=['','每种方法实收同样张数的三联，按真实路线分别核算步数。普通组第一段也是事前随机普通练习，不是事后成功诊断。共享路径只节省物理计算，不共享另一条学习流未付费的证据。事后给真实 F 的规则不是可部署上界；完整菜单的实得结果才给这里可选择空间的局部上界。']
    (rp/'TABLES.md').write_text('\n'.join(o)+'\n',encoding='utf8')
if __name__=='__main__':main()
