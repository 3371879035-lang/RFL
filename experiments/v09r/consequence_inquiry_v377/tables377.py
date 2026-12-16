"""Readable tables, from the independently rebuilt receipts."""
from pathlib import Path
import argparse,json,math
def read(p):return json.loads(p.read_bytes())
E=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');args=ap.parse_args();r=E/args.root;rep=r/'report'
    data=read(rep/'summary.json');cnt=data['counts'];fac=read(rep/'factor.json')['counts'];scope=read(rep/'scope.json')['counts'];by=read(rep/'sources.json')
    time=read(r/'training_end.json');ph=data['physical'];kset=('U','T');ar=list(by.keys());ar.sort(key=int);fmt=lambda v: ('%+.0f'%v) if v!=0 else '0'
    def cost(x):return f"{x:,}"
    lines=['# V377｜配对反馈与下一次实践：实测表','',
        f"学习有效时钟（所有来源完成历史初始化后）：{time['elapsed']:.1f} 秒，{time['waves']} 轮。训练加独立试用开启 {cost(ph['training']['opened'])} 项普通任务，实际 {cost(ph['training']['physical_steps'])} 环境步。冻结后独立开启 {cost(ph['blind']['opened'])} 项，{cost(ph['blind']['eligible'])} 项到达研究的决策点，另计 {cost(ph['blind']['physical_steps'])} 步。训练里的“开启”包含仅行至筛查前缀的任务。环境步包含共享实际路线、普通延续和重复前缀；不是每个组各有这么多个独立样本。U/T 是两种继承历史，不是两个独立总体。",'',
        '## 1．冻结后真正留用的策略','',
        '数值相对各自完全相同的早期策略＋晚期保持。净值=原多目标准则下改好数−改坏数；不是游戏得分或百分比。表中请求剔除等于默认的同义请求。','',
        '|调查／行动头|U 净值|U 好/坏/请求|T 净值|T 好/坏/请求|','|---|---:|---:|---:|---:|']
    arms=('keep','old376','uniform_scalar','uniform_joint','inquiry_scalar','inquiry_joint')
    def label(a):return {'keep':'不发晚期请求','old376':'上一轮留用应变网络','uniform_scalar':'均匀试／总得失','uniform_joint':'均匀试／结构反馈','inquiry_scalar':'按分歧试／总得失','inquiry_joint':'按分歧试／结构反馈'}[a]
    for a in arms:
        row=[label(a)]
        for k in kset:
            x=cnt[f'{k}/blind/{a}'];row += [fmt(x['net']),f"{x['better']}/{x['worse']}/{x['ask']}"]
        lines.append('|'+'|'.join(row)+'|')
    lines+=['','四种学习器未经过整案留用筛选的最后一版候选，按相同顺序的后四行：'+ '；'.join(k+' '+', '.join(fmt(cnt[f'{k}/blind/{a}_candidate']['net']) for a in arms[2:]) for k in kset)+'。','',
        '## 2．完整反馈是否改变了学习与使用','',
        '|调查|起点|新鲜配对数／成对路线步|随机审计三类 Brier：总得失→结构（低好）|三类对数损失：总得失→结构（低好）|整案采用：总得失／结构|结构−总得失，各来源净差|','|---|---|---:|---:|---:|---:|---|']
    for q in ('uniform','inquiry'):
        for k in kset:
            pc=cnt[f'{k}/practice_cost/{q}'];left=cnt[f'{k}/forecast/{q}_scalar'];right=cnt[f'{k}/forecast/{q}_joint'];al=cnt[f'{k}/adopt/{q}_scalar'];aj=cnt[f'{k}/adopt/{q}_joint']
            dv=[by[i][f'{k}/blind/{q}_joint']['net']-by[i][f'{k}/blind/{q}_scalar']['net'] for i in ar]
            lines.append(f"|{q}|{k}|{cost(pc['pairs'])}／{cost(pc['steps'])}|{left['sign_brier']/left['n']:.5f} → {right['sign_brier']/right['n']:.5f}|{left['sign_nll']/left['n']:.5f} → {right['sign_nll']/right['n']:.5f}|{al['accepted']}／{aj['accepted']}（各 {aj['tests']} 次）|"+'、'.join(map(fmt,dv))+'|')
    lines+=['','每种调查内部，两学习器真正看到相同已付费配对、同一批次顺序、相同参数量和优化步数。两套调查之间配对数相等，但试的路线不同，实际步数列在上方。历史初始化另外消化每种起点 '+str(cnt['U/warm']['pairs'])+' 份旧练习配对，并非新经验。预报读数来自各自最后的**候选**，不拿保持策略的零动作冒充精准预报。','']
    for k in kset:
        d=cnt[k+'/trial_shadow'];n=cnt[k+'/next_query_shadow'];a=fac[k+'/factor/all']
        lines.append(f"- **{k}**，同一提案学习器和优化器起点、同样训练量，加入本轮新反馈而非只重读过去：在 {cost(d['roots'])} 次独立试用机会中，候选命令改变 {cost(d['changed'])} 次，实测更好 {d['better']}、更坏 {d['worse']}，净 {fmt(d['net'])}。在随后实际练习中，保持对应的另一个模型及抽签不变，有 {cost(n['issued_diff'])}/{cost(n['roots'])} 张试验票会改投另一请求。不同轮同一来源不可作独立科学样本。")
        groups=['only_timing','only_conditional','either_alone','neither_alone']
        vals=[fac[k+'/factor/'+p]['n'] for p in groups];lines.append('  - 对上述改变的候选，仅替换“什么时候执行会分开”即可解释、仅替换“分开后的实际取舍”即可解释、二者各自皆可、单独均不足：分别 '+ '／'.join(map(str,vals))+' 次。这是模型内部的概率分解，不是现实事故的责任占比。')
    lines+=['','## 3．哪些失误仍然存在','',
        '|起点/学习方法|留用模型自己决定干预的案例：预计净改善／实得|其中高估获益量／低估损害量（带符号）|保持却被独立随机试验找到更好方案|曾有完全相同新实践输入/请求的审计例|','|---|---:|---:|---:|---:|']
    for k in kset:
        for a in arms[2:]:
            calc=fac.get(f'{k}/calibration/{a}/live/issued',{});cnt0=cnt[f'{k}/known_alternative/{a}'];xx=scope[k+'/'+a.split('_')[0]+'/audit']
            txt='无已发请求' if not calc.get('n') else f"{calc['pred_net']:+.1f}／{fmt(calc['net'])}（{calc['n']} 次）";extra='—' if not calc.get('n') else f"{calc['pred_gain']-calc['gain']:+.1f}／{calc['harm']-calc['pred_harm']:+.1f}"
            lines.append(f"|{k}/{a}|{txt}|{extra}|{cnt0['kept_and_uniform_improved']}（随机探针共发现 {cnt0['uniform_improvement']}）|{xx.get('seen_exact',0)}/{xx['roots']}|")
    lines+=['','冻结审计随机试的是一个不同请求，未试动作不补零。下面的实践矛盾只证实有限样本确实出现过，不等于环境的理论不可预测率。']
    for k in kset:
        for q in ('uniform','inquiry'):
            x=scope[k+'/'+q+'/practice'];u=cnt[f'{k}/action_partition/{q}/joint_moves_only'];s=cnt[f'{k}/action_partition/{q}/scalar_moves_only'];b=cnt[f'{k}/action_partition/{q}/both_move_different']
            lines.append(f"- {k}/{q}：{x['keys']} 种实际输入＋已试请求，{x['both_sign_keys']} 种亲自见过相反净后果；在这些数据上至少 {x['min_opposite_mistakes']} 次正／负不能被同一个确定结论同时判对。“结构单独动／仅标量动／双方都动但选择不同”对实际净差贡献 {fmt(u['net'])}／{fmt(s['net'])}／{fmt(b['net'])}。")
    lines+=['','来源分表、原始结果、能否重建实际候选，以及双向实例见同目录报告。']
    (rep/'TABLES.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
