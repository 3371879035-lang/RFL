from audit546 import *
d=read("RESULTS.json")['dev'];a,b,c=d["panels"]
g=read("decomposition.json")["dev"]["groups"]
h=read("diagnosis.json")["dev"]
z=read('boundary.json')['all']

r=read('RESULTS.json');d0=read("decomposition.json");w=read("wire.json")
out=[]
def L(*lines):out.extend(lines)
def table(cols,rows):
 L('|'+cols+'|','|'+'---|'*(cols.count('|')+1))
 for row in rows:L('|'+'|'.join(str(t) for t in row)+'|')
 L('')
def f(x):return '—' if x is None else '%.6g'%x
def pct(x):return '—' if x is None else '%.3f'%(100*x)
def ci95(e):
 return '—' if not e.get('n') else f"{f(e['mean'])} [{f(e['lo'])}, {f(e['hi'])}]"
L('# v546 | 完整复核表','',f"**VERIFIED {r['status']}**　统计结果：`RESULTS.json`（{sha('RESULTS.json')}）。",'',
 '## 物理与行为核验','',f"原生参考 {sum(m['cases'] for m in w['parity'])} 例、{sum(m['frames'] for m in w['parity']):,} 帧；条件程序 {sum(m['ref'] for m in w['rows'])} 例，其中双编辑 {sum(m['two'] for m in w['rows'])} 例。共 {sum(m['replays'] for m in w['rows']):,} 次同带首次分歧核验。隔离诊断在可生成候选的根上先平均，不能当策略胜率。",'')
table('图组与 shift|有效根|条件 D %|坐标 D %|差，比例 [95% CI]|校正 p',[(k,e['gain']['n'],pct(e['condition']),pct(e['coord']),ci95(e['gain']),f(e['adj'])) for k,e in d0['wire'].items()])
names=dict(relative_pre='误差 vs Pre',relative_summary='误差 vs 独立摘要',relative_mismatch='误差 vs 错配',top_pre='首选逃脱 vs Pre',hold='实修终选 vs 守 A',repeat='Repeat 无依据反向',withdraw='失效主动撤回',recovery='失效第三批逃脱',loss='稳定记忆少捕获',s_fail='少捕获 vs s',s_early='前两块少捕获 vs s',s_esc='额外逃脱带 vs s',s_time='提前达标步数 vs s',s_repeat='少同类复发 vs s',m_fail='少捕获 vs m')
for stage in ('dev','formal'):
 if stage not in r:continue
 panels=r[stage]['panels'];a,b,c=panels
 L('## '+stage+' 三族硬门','',
 '单位：独立根/流。误差为根内中心化 MSE 差；首选、实修、失效两项为比例差；Repeat 为反向率（小为好）；稳定和流为每根或每流的次数或步数。除 Repeat 外，正数有利 RFL。双侧 95% CI 为未校正描述，Repeat 正式判据看精确二项上限，不用普通均值区间。单侧同时界、校正 p 及功效按 6/3/6 各族内校正。半效应需求是折算至未筛选根的最小估计，表中 — 为未能规划，4096 功效栏的 0 也含方向不对而不规划。熟悉/留出是两个预先分层的描述性点估计，不据此另选模型。','')
 for k,p in enumerate(panels,1):
  T=p['tests']
  L(f"### 族 {k} · {sum(e['passed'] for e in T.values())}/{len(T)}，面板 {p['N']}，覆盖 {'通过' if p['coverage'] else '失败'}",'')
  table('项目|n|均值 [95% CI]|同时界|校正 p|判定|半效应需根|4096 功效 %|熟悉|留出',
   [(names[name],e['n'],ci95(e) if name!='repeat' else f(e.get('mean')),f(e.get('bound')),f(e.get('p_adj')),'过' if e['passed'] else '未过',e['need'] or '—',pct(e['power4096']),*[f(p['maps'][key]['tests'][name].get('mean')) for key in ('familiar','held_out')]) for name,e in T.items()])
 L('### 覆盖、改选与全部完整流','')
 rows=[]
 for k in ['pre','summary','mismatch','strong','contrast_arm','repeat']:
  e=a['diagnostics']['escape_'+k];y=(a['tests']|a['diagnostics'])['top_'+k]
  rows.append([k,e['n'],a['counts'].get('change_'+k),round(e['total']*24),round((e['total']+y['total'])*24),round(y['total']*24),ci95(y)])
 table('参照|根|不同首选|参照逃脱|Full 逃脱|净增带|根逃脱率差 [95% CI]',rows)
 L('r 完整，s 强普通，d 独立摘要，m 屏蔽未试过程，c 清记忆。x 为含对比损失的伴随对照，s 的 product 列指绝对逃脱预测均值。carry_R/S/D/X 是另计等预算且从上一块提交开始的延续流，仅作诊断。捕获、复发均来自真实预算实践；独立逃脱来自每块提交后的 16 条评分带。未达连续三块≥50%以第9块计。末次截断仍计物理成本。','')
 for label,cc in [('全体',c)]+list(c['maps'].items()):
  L('**'+label+'**','')
  table('臂|捕获|前两块|独立逃脱|均达标步|同类复发|全部复捕|截断步|首块捕获|延续捕获|切换捕获',[[arm,*[f(cc['counts'][arm+'_'+k]/(cc['tests']['s_fail']['n'] if k=='time' else 1)) for k in ('fail','early','esc','time','repeat','recapture','censored','initial','stable','switch')]] for arm in ('r','s','d','x','m','c','carry_R','carry_S','carry_D','carry_X')])
 L('### 三因子校准与条件后果','',
 '每行是程序对×带的汇总，根内不独立。D 为动作序列不同，C 为逃脱翻转，U 为有利翻转。三列百分数为 实测 / 预测，预测分别按全部带、实际 D 带、实际 C 带加权。条件救回/改坏均除以 D。无预测的行不填，特别是流 r vs s 不是同一现任的提名问题。分歧无翻转对数指至少有一带 D 但每条逃脱标志均不变，不是净差恰好零。','')
 mapping=dict(unseen='未试 vs A',success='A 成功',partial='实修',other='其他',all_final='全终选',memory='突变 vs old',expired='确认失效',stream='流 r vs s',initial='流首块',stable='流延续',switch='流切换')
 for key in ['all','familiar','held']:
  L('**'+key+'**','')
  rows=[]
  for k,m in d0[stage]['groups'][key].items():
   tag=mapping[k.replace('_revised','') if k!='all_revised' else 'all_final']+('·换案' if k.endswith('_revised') else '')
   rows.append([tag,*[m.get(u,0) for u in ('cases','tapes','D','C','rescue','harm','net','changed_but_equal')],*[pct(m.get(u))+' / '+pct(v) for u,v in zip(('P_D','PC_D','Y_CD'),m.get('predicted',[None]*3))],pct(m.get('R')),pct(m.get('B'))])
  table('分组|对数|带|D|C|救|坏|净|分歧无翻转对|D %|C/D %|U/C %|救/D %|坏/D %',rows)
 L('### 训练、采纳和标签稀疏度','',
 '四折净值为同块实修终局层（local1），12 带逃脱率差按根加总，不是开发评分。各臂同根同配额，实修子集因各自首改不同。SD12 按组内方差估计。','')
 cal=read(stage+'/calibration.json')
 table('臂|校准行|实修内层可用根|raw内层|natural内层|typed内层|实修锁定|挑战者|4带无翻转 %|12带无翻转 %|SD4|SD12|D %|C/D %|U/C %',[(k,e['n'],z['n'],*map(f,z['gain']),e['winner']['local1'],m['n'],pct(m['noC4']),pct(m['noC12']),f(m['sd4']),f(m['sd12']),pct(m['pd']),pct(m['pc']),pct(m['py'])) for k,m in read('noise.json')[stage].items() for e in [cal[k]] for z in [e['competition']['local1']]])
 heads=read(stage+'/heads.json')
 table('训练持出选择|有效根|direct 逃脱|product 逃脱|预锁定',[(arm,v['n'],v['metrics']['direct'][0],v['metrics']['product'][0],v['selected']) for arm,v in heads.items()])
 G=read('funnel.json')[stage]
 L('### 变化环境：全菜单可达、提名、采纳（每根16条确认带）','',
 '同带上限是事后最大值，必然乐观；分半后发现选案与确认评分独立。确认可救指至少一个候选在确认带严格胜 old；两半正指同一候选两组带均正。提名净增对所有根计，空菜单留守。拒正/拒负指拒绝方案在确认带上实际正/负的根数。','')
 table('组|根|菜单均逃脱0|确认可救|两半正|同带上限|发现后确认|提名|最终|可救未提中|拒正|拒负',
 [[k,v['n']['n'],*[round(v[t]['total']) for t in ('all_zero','possible','both','oracle','disc_gain','nom_gain','final_gain','opportunity_missed','lost_to_rejection','helped_by_rejection')]] for k,v in G.items() if 'n' in v])
 L('### 未试头分解','')
 table('组|根|直接与乘积头不同|乘积比直接多逃脱|Full−Pre|Full−独立摘要|Full−错配|Full−强普通',
 [[k,v['direct']['n'] if 'direct' in v else v['different']['n'],*[round(v[t]['total']) for t in ('different','product_vs_direct','full_vs_pre','full_vs_summary','full_vs_mismatch','full_vs_strong')]] for k,v in G.items() if 'different' in v])
L('## 开发门控拆解' ,'',
 '增量定义为根内去中心化后相对参照的预测变化。对齐项 2〈δ,y−ref〉，代价 ‖δ‖²。参照 Summary 是独立摘要，内部摘要是同网络屏蔽过程的视图。pre_shrink 是持出头收缩前，selected 是持出锁定头收缩后，gated 是门控直接头；未经门控的预测从提交中读取，非重新训练。','')
table('地图|预测|参照|对齐|代价|净误差改善 [95% CI]|首选逃脱数',[(k,mode,ref,f(v[mode+'_'+ref+'_aligned']['mean']),f(v[mode+'_'+ref+'_cost']['mean']),ci95(v[mode+'_'+ref+'_net']),round(v[mode+'_top']['total'])) for k,v in read('boundary.json').items() for mode in ['ungated','gated','pre_shrink','selected','summary_branch'] for ref in ['Pre','Summary']])
L('## 证据文件','',
 'RESULTS.json 保留全部主门、分层、点估计、未过项、首个负例根；decomposition.json 逐组含最大正负例；diagnosis.json 逐类回滚与追加、捕获阶段和速率分层；boundary.json 直接头与三因子头的反事实排序；calibration_diagnostic.json 预测减实测的三因子偏差与按根合并残差的一阶 95% 半宽、四分位描述；noise.json 原始标签稀疏度。主检验由 audit546.py 复算。')
with open('TABLES.md','x',encoding='utf8') as fp:fp.write('\n'.join(out).replace(chr(92)+chr(96),chr(96))+'\n')
