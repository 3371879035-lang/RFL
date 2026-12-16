from arena449 import *
import csv
LAB={'self':'按预计可验证的行动收益自选试验','ordinary':'普通补练最有希望的整套，允许停止和复验','ordinary_fixed':'两次普通补练＋固定三次确认','yoked_end':'自选的相同问题和费用，探索时只读输赢','yoked_unread':'自选的相同问题和费用，探索时不读回执','gate3_same':'同样探索和同一提名，一律三次整套确认','direct':'不额外探索，直接提名并自适应确认','four_self':'自选试验但仅限原四种整套','four_ordinary':'相同原四种的普通补练','prior_self':'只用发现批训练的自选模型','original448':'原V448的四种方案和普通三次验证','keep':'保留原方案'}
LAB.update(adopted_gate_same='同一提名，训练留出选择的停止方法',ordinary_same_count='普通补练但探索次数逐案相同',best_fixed_same='同一提名，按上批实测选定全局固定次数',learned_gate_same='同一提名，按亲历复试收益学习停止')
def fmt(a,d=2):
    return '未测' if a is None else f'{a[0]:+.{d}f} [{a[1]:+.{d}f}, {a[2]:+.{d}f}]'
def main():
    r=rd(ROOT/'result.json');audit=rd(ROOT/'audit.json');p=r['phases'];a=r['arms'];C=r['contrasts'];O=r['opportunity'];stat=audit['counts']['field'];f0=rd(ROOT/'prior'/'lock.json');f1=rd(ROOT/'learned'/'lock.json')
    L=['# V449｜让反馈决定下一次完整实践','本轮在旧实验之外新建实验；指标比较在本轮同起点上重测，不是把往年分数平移。','','## 从历史到整套实践','失败后仍打平的局面，原先只有两项建议开关共四套。现在保留原来两个有证据支持的时点与触发指令，开放合法指令的组合，让模型自行提名完整改法，普通补练权限相同（不是开放式发明行动或真因）。每次实际花费都算入相同的252步预算。探索最多两次；它可以直接进入整套确认、重试或换方案；确定提名后在另一批独立扰动中实试，不再换候选。最多四次确认，合计实测为正才保留。过程分组、条件预测、行动倾向、试不试由真实经历学习，配合固定的有限前瞻决策公式。','', '## 实际投入','| 阶段 | 不同适用起点 | 适用分支 | 环境采集实耗（分钟） |','|---|---:|---:|---:|']
    for k,t in [('discovery','发现：全部合法整套实践＋独立普通应用'),('active','主动：亲自购买实际全套，回执用于下一轮学习'),('field','盲场（不算训练）')]:
        u=p[k];L.append(f"|{t}|{u['roots']:,}|{u['rows']:,}|{u['minutes']:.2f}|")
    L += [f"两批训练经历采集共{p['discovery']['minutes']+p['active']['minutes']:.2f}分钟；两次神经网络拟合用{(f0['seconds']+f1['seconds'])/60:.2f}分钟、共{f0['updates']+f1['updates']:,}次优化器更新，主网{f1['parameters']:,}个参数。没有将盲场和读回计成训练。各阶段新起点无交叉，原始回执核对见audit.json。",'','## 同一批到达、实际做了什么','后果相对带入的完整方案；均值按起点等权。为了显示小差异，外部后果和时窗内后果均×1000，并非胜率或百分比。后者假定验证期间继续用带入者、以后用通过验证的新方案，并非探索时把奖励也算作部署收益。区间为3000次起点配对重采样的探索性95%区间。','|方法|探索0/1/2次|确认0/1/2/3/4次|提名/留下新旧改法合计|留下中原四种之外|后续外部后果×1000|扣除试错的252步后果×1000|每案步费|','|---|---|---|---:|---:|---:|---:|---:|']
    for k,t in LAB.items():
        u=a[k];m=u['summary'];L.append(f"|{t}|{'/'.join(map(str,u['search_hist']))}|{'/'.join(map(str,u['gate_hist']))}|{u['nominated']}/{u['committed']}|{u['committed_new']}|{fmt(m['future'])}|{fmt(m['area252'])}|{m['fee'][0]:.2f}|")
    L+=['','## 不能混淆的几个对照','|左组 − 右组|预算内后果×1000|未来外部后果×1000|实际费差|最终做法不同|改变后更好/相等/更差|','|---|---:|---:|---:|---:|---|']
    for k,u in C.items():
        aa,bb=k.split(' - ');m=u['paired'];L.append(f"|{LAB[aa]} − {LAB[bb]}|{fmt(m['area252'])}|{fmt(m['future'])}|{fmt(m['fee'])}|{u['finals_differ']}|{'/'.join(map(str,u['changed_better_tie_worse']))}|")
    L+=['','## 可改空间、亲自试过以后是否改主意',f"事后把32份独立通常应用分两半，两半都观察到至少一个优于带入方案的选择：原四套 {O['old_four']['observed_better_both_halves']} 案，扩大后 {O['expanded']['observed_better_both_halves']} 案。其中 {r['only_new_observed_better']} 案只能在扩大后的动作中观察到稳定优势。这是盲场描述而非训练标签，有限采样也不能排除别处的微小收益。",f"自选模型实际买 {stat.get('self_paid_questions',0)} 个探索对照，{stat.get('self_submitted_command_changed',0)} 个实际提交命令或长度不同；有 {stat.get('self_conditional_opposed',0)} 个在试前列出会建议不同程序的两个模式；实际回执后两模式相对次序翻转 {stat.get('self_rival_reversals',0)} 次。当前最希望拿去确认的程序即时改变 {stat.get('self_change_after_purchase',0)} 次，其中 {stat.get('self_tie_and_change_after_purchase',0)} 次探索终局仍打平。各预报在该策略接收付费记录前签发，可按实际费用与实测符号核对；有时费用本身也会改变决策，因果分量以同问题屏蔽组为准。",f"自选组提名的改法里，两半未来都优于带入者共{a['self']['both_halves_better_nom']}次，真正留下{a['self']['both_halves_better_retained']}次；普通补练分别{a['ordinary']['both_halves_better_nom']}/{a['ordinary']['both_halves_better_retained']}。不把所有平局算作真实无用。"]
    for k,v in audit['examples'].items():
        L.append(f"- {k}：真实起点{v['root']}分支{v['branch']}，试程序{v['q']}，终局差为{v['terminal_difference']}；模式{v['modes']}试前分别建议{v['recommendations']}，对实际读数概率{v['forecast_of_this_observation'][0]:.3f}/{v['forecast_of_this_observation'][1]:.3f}，相对赔率{v['prior_odds']:.2f} → {v['posterior_odds']:.2f}；即时提名{v['immediate_nom_before']}→{v['nom_after_read']}，最终提名{v['nom']}，整套实试留下{v['self_kept']}（屏蔽探索回执留下{v['unread_kept']}）。")
    L += ['','## 边界','这里只检验给定两个行动时点、最多16个合法程序、两类调度任务和有上限的试验选择。预计信息价值、工作模式以及条件独立只是局部可检验模型；一案证据不等于排他真因。主动拟合后变好或变差都不是通用算法的证明。详情见MODEL.md、PROTOCOL.md、result.json、audit.json、comparisons.csv。']
    with (ROOT/'RESULTS.md').open('x',encoding='utf8') as f:f.write('\n'.join(L)+'\n')
    with (ROOT/'comparisons.csv').open('x',encoding='utf-8-sig',newline='') as f:
        cw=csv.writer(f);cw.writerow(['contrast','metric','estimate','low','high','different_nominees','different_final'])
        for k,u in C.items():
            for m,v in u['paired'].items():cw.writerow([k,m,*v,u['nominees_differ'],u['finals_differ']])
if __name__=='__main__':main()
