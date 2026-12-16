"""Compact numerical report from the independently read artifacts."""
from pathlib import Path
import json,argparse
E=Path(__file__).resolve().parent
def rd(p):return json.loads(p.read_bytes())
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);r=E/ap.parse_args().root;rep=r/'report'
    st=rd(rep/'summary.json');s=st['metrics'];by=rd(rep/'sources.json');dg=rd(rep/'prediction_diagnostic.json')['counts'];ss=rd(rep/'one_stream.json')['counts'];run=rd(r/'exit.json');cfg=rd(r/'start.json')['cfg'];rs=('ordinary','pooled','rfl');lines=['# V381 实测数据','', 'U/T 使用同源普通任务和不同的原策略及历史，不是两批独立种子。下列净值=实际找回目标且不损失原成果的次数−损害原有成果的次数；相对同根原策略，非独立胜率。','', '| 阶段 | 轮数 | 普通起点 | 研究时机 | 环境步 |','|---|---:|---:|---:|---:|']
    for ph,p in st['physical'].items():
        w=run['waves'].get(ph,cfg['blind_panels'] if ph=='blind' else 1);lines.append(f"| {ph} | {w} | {p['opened']:,} | {p['eligible']:,} | {p['steps']:,} |")
    for k in ('U','T'):
        t=k+'_';lines+=['',f'## 继承历史 {k}','','| 方案 | 整案试用：补救 / 伤害 | 来源采用数 | 冻结原候选：补救 / 伤害 / 净 | 最终留用：补救 / 伤害 / 净 |','|---|---:|---:|---:|---:|']
        for a in rs:
            key=t+a+'_';v,c,u=(s[key+n] for n in ('trial','candidate','used'));lines.append(f"| {a} | {v['gain']}/{v['harm']} | {v['adopt']}/{v['attempts']} | {c['gain']}/{c['harm']}/{c['net']:+} | {u['gain']}/{u['harm']}/{u['net']:+} |")
        lines+=['','| 候选 | 保持整案 / 只改后续 / 改早再应对 | 预报净 / 实际净 | 自己两条延续中有一条可补救 / 实际选中 | 两拍联合才有利：可达 / 选中 |','|---|---:|---:|---:|---:|']
        for a in rs:
            ky=t+a+'_';ca=s[ky+'candidate'];scope=s[ky+'scope'];lines.append(f"| {a} | {ca['parent']}/{ca['original_early_react']}/{ca['changed_early_react']} | {ca['expected']:+.1f}/{ca['net']:+} | {scope['available']}/{scope['found']} | {scope['unique_joint_available']}/{scope['unique_joint_found']} |")
        lines+=['','| 来源 | ordinary 原候选 / 留用 | pooled 原候选 / 留用 | rfl 原候选 / 留用 |','|---|---:|---:|---:|']
        for i in cfg['sources']:
            b=by[str(i)];lines.append('| '+str(i)+' | '+' | '.join(f"{b[t+a+'_candidate']['net']:+}/{b[t+a+'_used']['net']:+}" for a in rs)+' |')
        oc=s[t+'old_cost'];a=s[t+'Aalternatives'];lines+=['',f"旧案获取成本：{oc['tickets']:,} 次失败调查，{oc['logical_alternatives']:,} 条续行、{oc['logical_steps']:,} 个续行环境步。普通组不新增读取此次失败案本；汇总与条件组历史成本相同。",f"新普通探索 A（三组完全同票）：{a['n']:,} 种替代，实际补救 {a['gain']}、伤害 {a['harm']}、净 {a['net']:+}；替代路径 {a['steps']:,} 步，另计同根父路径。",'','| B 练习 | 同根票 / 两续行逻辑数 / 不同于父的程序数 | 两条续行的环境步 | 所试续行补救 / 伤害 | 更新前所选整案补救 / 伤害 |','|---|---:|---:|---:|---:|']
        for a in rs:
            bb=s[t+a+'_Bpractice'];on=s[t+a+'_Bprequential'];lines.append(f"| {a} | {bb['tickets']:,}/{bb['n']:,}/{bb['distinct_extra']:,} | {bb['logical_steps']:,} | {bb['gain']}/{bb['harm']} | {on['gain']}/{on['harm']} |")
        lines+=['','| 普通实践中行动前的预报 | 全部：Brier / 平均净预报 | 真正父失败：Brier / 平均净预报 | 父已达目标：Brier / 平均净预报 |','|---|---:|---:|---:|']
        for a in ('casebook','pooled_book',*rs):
            rr=[dg[k+'/explore/'+n+'/'+a] for n in ('ordinary','parent_failed','parent_succeeded')];lines.append('| '+a+' | '+' | '.join(f"{v['brier']/v['n']:.4f}/{v['expected']/v['n']:+.4f}" for v in rr)+' |')
        ds=s[t+'rfl_direct_memory'];ex=ss[t+'rfl_candidate'];lines+=['',f"条件案本的直接影响：锁定学成参数、保留同一早决定，把末拍上下文参考换成同份历史的边际统计，{ds['late_requests_changed']:,} 次请求会不同。相对换成边际参考，保留条件参考有 {ds['better']} 次更好、{ds['worse']} 次更坏，净 {ds['net']:+}。",f"单流接口复现候选 {ex['accepted_streams']:,} 条。相同完整早输入、相同早决定、相同当拍合法菜单和自然响应的重复组中，{ex.get('action_switch_groups',0)} 组出现实际末拍请求不同。没有这种可比重复时不能用此指标否定应变。"]
    lines+=['','[预测与机会拆分](prediction_diagnostic.json) · [个案轨迹](examples.json) · [逐面板](panels.csv) · [单流回放](one_stream.json)']
    with (rep/'TABLES.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
if __name__=='__main__':main()
