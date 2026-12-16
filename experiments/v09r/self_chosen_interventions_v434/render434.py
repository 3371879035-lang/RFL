from public434 import *
fmt=lambda x:f'{x:+.5f}'
ci=lambda a:f'{fmt(a[0])} [{fmt(a[1])}, {fmt(a[2])}]'
axes=['A的新增目标','A的原有能力损失','B的新增目标','B的原有能力损失'];acts=['原法','A','B'];events=['请求没有不同','请求不同但两步内未见公开状态差','两步内出现公开状态差','没有共同后继可比']
def main():
 z=read(HERE/'result.json');m=z['main'];s=z['secondary'];fit=z['training'];start=read(HERE/'fit'/'start.json');ext=z['external'];op=ext['opportunity'];ac=m['arms'];cs=m['comparisons'];qs=m['questions'];p=qs['chosen'];cl=m['clause']['chosen'];au=read(HERE/'live1'/'audit.json')
 lines=['# V434｜同一份反馈，选哪段历史回去试？','','在原本有争议、首选整套已针对原法连续两次试平的失败任务里，先跑五次原法。选试验时模型知道此前两次打平，但看不到在这五段经历上改法的后果；它只凭已经看到的历史，亲自选择其中一个具体情形，回到相同扰动测试整套A和B。它还必须事先指出最想分清的具体问题：哪一份改法的目标达成或原有能力损失，在以后更可能增加、不变还是减少？实际看到的结果和局部过程才用来改主意。','','## 训练与新现场','',f"D421、R425、B422 分别有 {start['archive_roots']['D']:,}、{start['archive_roots']['R']:,}、{start['archive_roots']['B']:,} 个不同历史根，本轮比V433拟合来源多了 {start['archive_roots']['B']:,} 个真实历史根。训练/验证为 {start['train']:,} / {start['dev']:,}；每个根有24次真实配对历史，重复抽样不作为新任务。三个独立初始化各优化10分钟，累计 {fit['active']/60:.2f} 分钟、{fit['steps']:,} 次梯度更新；每个网络 {fit['parameters']:,} 个可训练参数。它是三个短程成员而不是一个网络单跑30分钟。",'','| 成员 | 验证损失：1 / 3 / 10 分钟（低好） | 据此部署 |','|---|---|---:|']
 for i,v in enumerate(fit['selected']):
  a=[r for r in fit['rows'] if r['rep']==i];lines.append(f"| {i+1} | {' / '.join(format(t['dev'],'.5f') for t in a)} | {v['limit']//60} 分钟 |")
 lines+=['',f"外部历史C：{ext['roots']} 根中，按牌序自然遇到两次实平的 {ext['natural_two_ties']} 根进入；每根只取一次，不按效果挑。1/3/10分钟三个成员组成的相应集成，新根四分量三分类损失依次为 "+' / '.join(format(ext['results'][str(t)]['arms']['chosen']['nll'],'.5f') for t in (60,180,600))+'；不拿C或现场选权重。C是历史参考，不是本轮新现场。','',f"新现场 {m['n']} 个主要案例（{m['roots']} 根），另有 {s['n']} 个原一致双平案例（{s['roots']} 根）。先锁定情形、问题、各假说的过程和终点预言，以及各可能回执的行动表，再运行修改后的控制器；最终决定又先于32次独立扰动。原始数据中 {au['roots']:,} 个新现场根与训练/外部历史和上轮现场根重叠为 {au['overlap']}。",'','## 同任务比较','', '| 分支 | 留原法/A/B（案） | 对四分量8次符号的预测损失↓ | 后32次平均净后果↑ | 新目标↑ / 保护损失↓ | 主组诊断实际步数 |','|---|---:|---:|---:|---:|---:|']
 tab=[('chosen','自选现场+过程和后果'),('uniform','相同模型，随机现场'),('chosen_terminal','同一自选现场，遮掉过程'),('no_pair','遮住整个实试回执'),('ordinary_chosen','普通补练，用自选现场'),('ordinary_uniform','普通补练，用随机现场'),('ordinary_two','不预看，直接普通补练两整轮')]
 for nm,cn in tab:
  v=ac[nm];nl='—' if 'nll' not in v else f"{v['nll']:.5f}";lines.append(f"| {cn} | {' / '.join(map(str,v['acts']))} | {nl} | {fmt(v['net'])} | {fmt(v['goal'])} / {fmt(v['loss'])} | {v['steps']:,} |")
 lines+=['','净后果=新增目标达成减原有能力损失（两项均相对同扰动原法）。遮住回执为同执行遮蔽，表中列实际已跑的自选路线成本；如果真的不运行，不应收这笔干预费。普通两轮与有预看法都是每案8条实际轨迹，但时长不一定相同；同一自选路线的普通补练和遮过程则精确同一步数。','',f"自选比同模型随机：改变 {cs['uniform']['changed']} 个最终行动，更好/更坏/相同 {cs['uniform']['better_worse_flat']}；净差 {ci(cs['uniform']['net'])}，四分量预测损失改进（正为好）{ci(cs['uniform']['nll_gain'])}。自选比同路线普通：改变 {cs['ordinary_chosen']['changed']} 个行动，后果 {cs['ordinary_chosen']['better_worse_flat']}；净差 {ci(cs['ordinary_chosen']['net'])}。比径直两轮普通补练：净差 {ci(cs['ordinary_two']['net'])}，改变 {cs['ordinary_two']['changed']} 案、后果 {cs['ordinary_two']['better_worse_flat']}。区间为按任务根配对重采样的描述性95%区间，没有把32次扰动当作32个独立任务。",'','## 到底学会了什么','',f"5段候选中有 {m['at_least_one_baseline_difference']}/{m['n']} 案的原法公开经历特征不全相同，但同一案同时出现原法目标达成与未达成仅 {m['mixed_baseline_success']} 案。自选与随机选了不同情形 {m['different_route']} 案，真正收到不同的过程或后果回执 {m['different_receipt']} 案；两种实试终点的四分量不同 {m['different_terminal']} 案。并非每次换了情形都换来了新证据。有 {m['all_future_equal_original']} 案在32次中两个整套的两项后果每次都与原法相同。",'',f"自选的四类问题数（A目标 / A损失 / B目标 / B损失）{p['focus']}。事先同一问题的两种相反解释预言不同最常见过程的案例 {p['different_modals']}。实际过程计数（未改变请求 / 改请求但两步未见状态差 / 观察到状态差 / 无共同后继）{p['events']}。实际读完后，聚焦分量的最可能结论改变 {p['focus_post_change']} 案、以零变化为最可能 {p['unresolved']} 案；不能称为找到了唯一原因。",'',f"预期信息量自选/随机 {p['predicted_info']:.5f} / {qs['uniform']['predicted_info']:.5f} nats；对之后实际8次结果，自己那一个聚焦问题相对实试前的预测损失改进 {ci(p['focus_gain'])}。反方向检验：事前按不同假说给的**过程**预报，相对不分假说的预报对数增益 {ci(p['process_forward'])}；**终点**预报为 {ci(p['terminal_forward'])}。这是用事后真实8次结果核对试前预言，不是选好了真因再给模型。",'',f"对所问改法，{cl['eligible']} 案的已有三条控制器路线恰好能形成只差一条合法动作条款的严格干预；{cl['ineligible']} 案不能，不分派责任。前者中 {cl['exact']} 案通过当次实际请求对应核对，额外条款实际触发 {cl['triggered']} 案、两步内可见公开状态变化 {cl['public_changed']} 案、目标或保护后果改变 {cl['any_endpoint_changed']} 案。后32次有至少一次同条款产生后果差 {cl['future_ever_changed']} 案。这里检查了真实执行，而不是把观测相关性改名为归因。",'',f"次组：自选/随机/两轮普通净后果 {fmt(s['arms']['chosen']['net'])} / {fmt(s['arms']['uniform']['net'])} / {fmt(s['arms']['ordinary_two']['net'])}。自选相对随机的预测损失改进 {ci(s['comparisons']['uniform']['nll_gain'])}；改变 {s['comparisons']['uniform']['changed']} 个行动、更好/更坏/相同 {s['comparisons']['uniform']['better_worse_flat']}。次组不是主组的重复确认。",'','## 具体经历（事后选例，分母见上）','']
 for n,e in z['examples'].items():
  v=e['chosen_view'];t=v['d'];ax=v['axis'];rr=e['read'];a=e['acts'];pr=lambda x:'/'.join(format(i,'.2f') for i in x);term=e['future_goal_and_loss'];lines.append(f"- {n}｜根 {e['root']}，自选第{t+1}段、随机第{e['uniform_scene']+1}段；事前想分清「{axes[ax]}」。若其以后减少/增加，预言四种过程的概率分别是 {pr(v['forecast_process'][0])}、{pr(v['forecast_process'][2])}。实见「{events[rr['event']]}」。减少/不变/增加的判断从 {pr(e['prior'])} 到 {pr(e['after'])}。自选/随机/两轮普通最后选 {acts[a['chosen']]} / {acts[a['uniform']]} / {acts[a['ordinary_two']]}；原法/A/B在32次中的两项总差分别为 {term}。")
  cl0=e['clause']
  if cl0 and n=='one_clause':
   rule=cl0['rule'];lines.append(f"  控制器只差第 {rule[0]} 步把请求 {rule[1]} 换为 {rule[2]} 的一条条件动作。短/长控制器索引{cl0['controller_pair']}（0原法1A2B）；当次增加这条条款的目标/保护损失差为 {cl0['probe'][3:]}，在后32次中合计 {cl0['future_component_sum']}。这是该局部干预的效果，不是整场失败由它单独造成。")
 lines+=['','## 能分清什么、不能分清什么','',f"在历史C的描述性检查中，五条实际可选路线的过程或终点确有至少两种回执 {op['at_least_two_joint_receipts']}/{op['n']} 案；即使事后看全五条，当前模型可能改变最后行动仅 {op['routes_could_change_action']} 案，可能造成不同后16次净后果 {op['routes_could_change_held_mean']} 案。未选回执只用于此事后分析，不进入实际决策。",'',f"本轮现场物理合计 {z['physical']['episodes']:,} 条轨迹，{z['physical']['steps']:,} 步（含公共筛选、联合采集各分支及独立验证，不作为科学样本数）。这是小型通用模拟任务的条件干预测试，未部署到追逐地图。改法由既有候选器给出、只从五段可重访经验里选实际试验；尚不能声称自主发明机制或学得跨任务长期能力。八次结果的符号只是对可检验后果的描述，不是完整的因果理论。",'','证据：[试验方案](PROTOCOL.md)、[数学模型](MATH.md)、[训练](fit/done.json)、[全量表及案例](result.json)、[现场原始核对](live1/audit.json)。历史特征提取首次输出到旧目录下一个新建目录，已核对全部32份数据SHA后原字节迁回；原清单及错误协议指针见 data/bound_first.json，未覆盖旧实验文件，没有因此重跑环境。']
 # Descriptive case audit: remove only the new paired receipt, not the old history or the controls.
 from report434 import setup,OUT,gzip
 different=0;examples=[]
 for worker in au['workers']:
  with gzip.open(OUT/f"verified_{worker['i']}.json.gz",'rb') as f:
   for r in json.load(f):
    if r['sv']!=1:continue
    a=r['locked']['acts'];before=a['no_pair'];after=a['chosen']
    if before==after:continue
    different+=1;r=setup(r);y=r['_y'].sum(0).astype(int);gain,lost=map(int,y[after]-y[before])
    if gain==lost:continue
    vi=r['views']['chosen'];zz,mm=r['all_receipts'][str(vi['d'])]
    examples.append((r['root'],acts[before],acts[after],acts[a['chosen_terminal']],list(map(int,VEC[zz])),gain,lost,gain-lost))
 assert different==cs['no_pair']['changed'] and len(examples)==sum(cs['no_pair']['better_worse_flat'][:2])
 lines+=['','## 同一模型到底有没有因为真实反馈而改主意？','',f"固定模型、已见历史和同一次试验，只遮住或给它看真实的配对结果。{m['n']} 个主案例中，看到结果使 {different} 个行动改变。下表列出其中在后32次核实中净后果确实改变的全部案例，并非只挑最好的。终点回执按 A新增目标/A损失/B新增目标/B损失 排列，四个零代表这次都与原法打平。最后三列是相对遮住回执的32次**总差**，不是每次的均值。",'','|任务|遮住 → 看后|仅看终点也会选|当次四项终点差|后32次目标总差|损失总差|净总差|','|---|---|---|---|---:|---:|---:|']
 for root,a,b,c,y,g,l,net in sorted(examples):
  lines.append(f"| {root} | {a} → {b} | {c} | {' / '.join(map(str,y))} | {g:+d} | {l:+d} | {net:+d} |")
 lines+=['',f"与只看终点比较，补上过程信息单独改变了 {cs['chosen_terminal']['changed']} 个行动，后32次更好/更坏/相同为 {cs['chosen_terminal']['better_worse_flat']}。能改主意，不等于改对；本轮这组过程读数还没有体现出独立改善决策的收益。两次试验打平也不证明候选无用或无害。"]
 (HERE/'RESULT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
