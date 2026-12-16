from audit541 import *
doc=[]
def table(h,rows):
 doc.extend(['|'+h+'|','|'+'---|'*(h.count('|')+1)])
 for row in rows:doc.append('|'+'|'.join(map(str,row))+'|')
 doc.append('')
def num(x):
 if x is None:return '—'
 return '%.5g'%x
def interval(e):
 return '—' if not e.get('n') else f"{num(e['mean'])} [{num(e['lo'])}, {num(e['hi'])}]"
doc.extend(['# v541 | 经验覆盖、同失败配对与延续流补充表','','伴随诊断均不替换15项主门。'])
res=read('RESULTS.json')
for name,rows in read('evolution.json').items():
 p=Path(name);X=rows['exposure'];Z=rows['targets'];stats=rows['metrics']
 doc.extend(['## '+name+' | 训练曝光','',
 '训练每流第 3 块的监督菜单检查一次旧案。先前验证需 4 次≥3 胜，现首试被捕后分两批各 4 带；两批均≥2 胜记 A；两批均≤1 胜且同一候选两批均胜旧案记 B，其余低胜者记 C。层间不确定者和其他训练样本不丢弃，纳入背景。筛查只决定额外经历的纳入，不进输入。',''])
 table('臂|跨块延续|非初案延续|有其他底座/6144|额外训练验证步|验证通过|初试失败触发筛查|另用筛查带',[[a,*[x[k] for k in ('continuations','nontrivial','alternate_base_on_menu','validation_steps','verified','checked','screen_tapes')]] for a,x in X.items()])
 table('臂|额外独立筛查|旧案通过|A候选根|B候选根|C候选根|选入A|选入B|选入C|选入互异根|同根配对',[[k,*[v[j] for j in ('extra_roots','extra_validated','screen_A','screen_B','screen_C','chosen_A','chosen_B','chosen_C','chosen_distinct','chosen_paired')]] for k,v in X.items()])
 doc.extend(['额外筛查分叉每根每类至多一次；A 和 B/C 可来自同一根，计菜单不等于独立根，以下合并主流与额外经历。背景 b 包括第1块监督菜单。',''])
 table('臂|层|菜单|累计抽样|候选×带|D|C|U|P(C∣D) %|P(U∣C) %',[[a,k,v['n'],X[a]['draw_'+k],v['tapes'],v['D'],v['C'],v['U'],num(100*v['C']/v['D']) if v['D'] else '—',num(100*v['U']/v['C']) if v['C'] else '—'] for a,w in Z.items() for k,v in w.items()])
 doc.extend(['## 训练侧未试头选择','','独立持出 384 根，按有效根每根 12 带，共用入场动作和候选；净逃脱优先，相同则误差小者优先。',''])
 table('臂|有效根|直接头逃脱|三因子逃脱|直接头 MSE|三因子 MSE|锁定',[[a,v['n'],*[v['metrics'][k][0] for k in ('direct','product')],*[num(-v['metrics'][k][1]/v['n']) for k in ('direct','product')],v['selected']] for a,v in read(p/'heads.json').items()])
 doc.extend(['## 变化环境：独立筛查，独立确认','',
 'A/B/C：旧案原环境两批各 8 条均≥4，变化后首试被捕。A 变化后两批各 8 仍均≥4；B/C 均≤2，按**另两批各 8**是否存在同一候选均严格胜旧案区分。其他样本归 other。strict 是主门全部严格失效根（不要求首试被捕，和前面分组重叠）。每行分别以发现 16 带选出的最优案、模型提名、模型采纳与旧案在独立确认 16 带上作差。最后两列按根配对，不视带为独立样本。',''])
 table('组|根|全零菜单|旧案逃脱|发现后确认净|提名净|最终净|实际换案|换底座|救回|改坏|提名−发现 [95% CI]|采纳−提名 [95% CI]',[[k,v['n']['n'],*[round(v[t]['total']) for t in ('all_zero','old_escape','discovery_gain','nomination_gain','decision_gain','decision_revise','decision_base','decision_rescue','decision_break')],interval(v['nomination_minus_discovery']),interval(v['acceptance_minus_nomination'])] for k,v in sorted(stats.items())])
 doc.extend(['### 三类采纳后校准（只计换案，预测按观察到的分母加权）',''])
 def rate(n,d):return num(100*n/d) if d else '—'
 def cal(k,v):
  def a(t):return v.get('decision_'+t,{}).get('total',0)
  n,d,c,u=a('revise')*16,a('D'),a('rescue')+a('break'),a('rescue')
  return [k,int(n),int(d),int(c),int(u),rate(c,d),rate(a('pred_C'),d),rate(u,c),rate(a('pred_U'),c),rate(a('gain'),n),rate(a('predicted'),n)]
 table('组|带|D|C|U|C/D %|预测 %|U/C %|预测 %|净逃脱 pp|预测 pp',[cal(k,v) for k,v in sorted(stats.items())])
 doc.extend(['## 补充：八块全程延续 old，RFL 相对各对照','',
 '使用与主流同一批流另起闭环，各臂从第 2 块开始均自主延续上一块实际提交。与主门同预算但每块首案可能不同，同类复发不再具有共同首案条件。配对净改善，正数有利于完整 RFL；指标单位依次为次数、次数、带数、物理步、次数、次数、次数。',''])
 c=res[name]['panels'][2]
 table('组|对照|少捕获|早期少捕获|多逃脱|提前|少复发|延续少捕获|切换少捕获',[[tag,a,*[round(cc['diagnostics']['carry_'+a+'_'+k]['total']) for k in ('fail','early','esc','time','repeat','stable','switch')]] for tag,cc in [('all',c),*c['maps'].items()] for a in 'SD'])
 m=read('matched.json')[name];doc.extend(['## 严格失效集合内同失败配对','',
 'first 为首次受控两侧同时被捕，extended 含 first，为至多八次独立尝试的首个双捕配对，每根最多一次，策略只收到该回执而不是试次选择过程。按捕获匹配，不要求时长或轨迹相同。净逃脱来自另外16带。双侧精确 p 仅作描述。',''])
 table('组|根|稳定撤回|变化撤回|变化−稳定 [95% CI]|正/平/负|p|稳定净逃脱|变化净逃脱',[[k,z['stable']['n'],int(z['stable']['total']),int(z['changed']['total']),interval(z['rate_diff']),z['rate_diff']['wtl'],num(z['exact_p']),int(z['stable_net']['total']),int(z['changed_net']['total'])] for k,z in sorted(m['metrics'].items())])
 doc.extend(['## 自然频率校准：翻转概率（诊断，不参与提名）',''])
 table('组|根|D|C|实测 %|未校准 %|校准后 %',[[k,z['n'],z['D'],z['C'],*[rate(z[j],z['D']) for j in ('C','raw','adjusted')]] for k,z in sorted(m['flip'].items()) if z['D']])
Path('EVOLUTION.md').open('x',encoding='utf8').write('\n'.join(doc)+'\n')
