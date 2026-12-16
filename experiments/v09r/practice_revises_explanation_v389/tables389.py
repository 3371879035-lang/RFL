from pathlib import Path
import json,argparse
from collections import Counter
E=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');q=ap.parse_args();r=E/('wire1' if q.wire else 'run1');other=E/('extra_wire1' if q.wire else 'extra1');pair=E/('pair_wire1' if q.wire else 'pair1');cred=E/('credit_wire1' if q.wire else 'credit1')
    S=j(r/'report'/'summary.json');A=S['actions'];F=S['effects'];C=S['changes'];X=S['main'];tt=j(other/'exit.json')['physical'];sh=j(pair/'exit.json')['actual'];ch=j(cred/'exit.json');TR=j(r/'report'/'trust.json')['total'];cfg=j(r/'start.json')['cfg'];sources=[j(r/'report'/f'source_{i}.json') for i in cfg['sources']]
    out=['# V389 实测分组与分母','',f"正式实践 {X['train_seconds']:.2f} 秒，{X['waves']} 波。U/T 分别继承同一来源的不同历史；独立来源 {len(sources)} 个。下列补救或损害来自实走同起点与保持的差，不是整局得分或胜率。",'']
    def table(head,rows):
        out.append('| '+' | '.join(head)+' |');out.append('|'+'|'.join(['---']*len(head))+'|');out.extend('| '+' | '.join(map(str,row))+' |' for row in rows);out.append('')
    out+=['## 同一路径上实际提什么、结果怎样','']
    roles=['current','retained387','old','point','sham','linked','checked_old','checked_point','checked_linked','selected']
    labels=dict(current='实际现行 V385',retained387='曾经择留的 V387',old='原 V388 条件解释',point='同证据逐点学习',linked='真实根配对学习',sham='错配来源（同样的配对损失）',checked_old='实试择信＋原解释',checked_point='实试择信＋逐点',checked_linked='实试择信＋正确配对',selected='独立试用后真正择留')
    table(['冻结策略','U 出手','U 补救／损害／净值','T 出手','T 补救／损害／净值'],[[labels[a],*[z for k in ('U','T') for z in [A['blind:'+k].get(a+'/take',0),'/'.join(str(A['blind:'+k].get(a+'/'+n,0)) for n in ('gain','harm','net'))]]] for a in roles])
    out+=['出手按提交非保持请求计；是否提升按真实执行后的终局计。所有组共享相同普通任务起点、上游和晚期合法菜单。额外实践仅学习局部修正，不给现行臆造新预测。','']
    table(['真正提出不同动作时（前者 − 后者）','历史','请求不同','更好','更坏','持平','净差'],[[p,k,*[A['blind:'+k].get(p+'/'+n,0) for n in ('different','better','worse','tied','net')]] for p in ('linked>point','linked>sham','linked>old','checked_linked>linked','checked_linked>checked_point','checked_linked>current','linked>prior_revision') for k in ('U','T')])
    out+=['## 两条真实早期路径使同一晚期动作产生的后果差：能否预见','']
    def mse(v,sub,ar):return f"{v.get(sub+'/'+ar+'/sse',0)/v[sub+'/n']:.5f}" if v.get(sub+'/n',0) else '—'
    table(['随机四路问题','历史','实试','可在两路预测','效用变','由益转害或相反','原条件相同但效用变'],[[l,k,*[F[s+':'+k].get(n,0) for n in ('tickets','reached','effect_changed','sign_reversed','same_changed/n')]] for l,s in [('主冻结','blind'),('增样、不与主冻结重复','extension'),('合计','alltest')] for k in ('U','T')])
    table(['四路组','历史','分母','原解释 MSE','同票逐点','错配','正确配对'],[[g,k,F['alltest:'+k].get(g+'/n',0),*[mse(F['alltest:'+k],g,a) for a in ('old','point','sham','linked')]] for g in ('all','change','nochange','same_changed','reversal','legal_other') for k in ('U','T')])
    table(['历史（仅效用真变）','方法','方向正确','方向相反','未给方向（差≤1e−12）','只有保持终局变／只有修正终局变／都变'],[[k,n,*[F['alltest:'+k].get('change/'+n+'/'+x,0) for x in ('correct','wrong','abstained')],'/'.join(str(F['alltest:'+k].get('change_'+x,0)) for x in ('only_keep','only_repair','both'))] for k in ('U','T') for n in ('old','point','sham','linked')])
    out+=['MSE 是后果之差的均方误差，越小越好；无变化的多数情况也计入 all。错配保留每个侧面的公开状态、自己的预测与真实结果，只破坏另一侧属于哪个根。条件相同指旧二元条件相同，不等于它的整个数值预测相同。','']
    out+=['## 历史改变判断、实试改变信任','']
    table(['历史','原／逐点／配对择信','原建议异于现行','实际采纳','采纳部分净优势','未采纳部分原建议净优势','盲测择信净值','同出手比例随机期望净值','按练习总体二选一净值'],[[k,a,*[TR[k+':'+a].get(n,0) for n in ('different','take','accepted_adv','rejected_adv','checked_actual_net')],f"{TR[k+':'+a]['countmatch_expected_net']:.2f}",TR[k+':'+a]['global_net']] for k in ('U','T') for a in ('old','point','linked')])
    table(['历史','初始真实成对经验','新实践付费四路问题','可用新成对经验','每组购得普通选择比较','训练期新解释相对上次拟合改变了多少次普通候选','冻结整套获准来源数'],[[k,C['history:'+k]['warm_actual_pairs'],F['practice:'+k]['tickets'],F['practice:'+k]['reached'],X['totals']['practice'][k+'_ordinary_measured'],C['practice:'+k]['later_action_changed_by_new_fit'],C['history:'+k].get('adopted',0)] for k in ('U','T')])
    table(['第一轮真实矛盾反馈：只去掉一条票的配对差项','历史','可比较公开机会','数值预测变','普通原始请求变','实走更好／变坏／相同','净差'],[['不改均值项、不删历史',k,ch['changes'].get(k+'_eligible',0),ch['changes'].get(k+'_prediction_changed',0),ch['changes'].get(k+'_request_changed',0),'/'.join(str(ch['actual'].get(k+'_'+n,0)) for n in ('better','worse','same')),ch['actual'].get(k+'_net',0)] for k in ('U','T')])
    out+=['## 分来源，不把同一来源的大量回合当独立复制','']
    table(['来源','历史','四路可预测数','逐点−真配对 MSE','错配−真配对 MSE','实试择信配对−现行净值','本来源试用是否采用'],[[s['source'],k,s['effects']['alltest:'+k]['all/n'],*[f"{(s['effects']['alltest:'+k]['all/'+a+'/sse']-s['effects']['alltest:'+k]['all/linked/sse'])/s['effects']['alltest:'+k]['all/n']:+.5f}" for a in ('point','sham')],s['actions']['blind:'+k].get('checked_linked>current/net',0),bool(s['changes']['history:'+k]['adopted'])] for s in sources for k in ('U','T')])
    out+=['## 成本','']
    table(['批次','共同筛查起点','去重后结局路线','完整路线实走步','额外改变前缀步数','U 四路逻辑步','T 四路逻辑步'],[[ph,z['screened'],z['physical_routes'],z['physical_full_route_steps'],z['changed_preview_steps'],z['U_quad_logical_steps'],z['T_quad_logical_steps']] for ph,z in X['totals'].items()]+[['错配新动作（其余按原实走）','同盲测',sh.get('new_routes',0),sh.get('new_steps',0),'—','—','—'],['增加随机四路（不与原票重复）','同盲测',tt['new_routes'],tt['new_steps'],tt['preview_steps'],tt['U_logical_steps'],tt['T_logical_steps']],['单票作用追踪（不含已实走并复用）','原训练流',ch['actual'].get('new_routes',0),ch['actual'].get('new_steps',0),'—','—','—']])
    out+=['每条普通比较在同一起点最多实走保持、现行、候选；同一条原生路线可跨方法复用。表内完整路线步数不包含上游发现机会的所有计算，不把回放算作独立环境。实验未运行新的五组 RL 训练。']
    dest=(r/'report'/'tables.md') if q.wire else (E/'TABLES.md')
    with dest.open('x',encoding='utf8') as f:f.write('\n'.join(out)+'\n')
if __name__=='__main__':main()
