from world437 import HOME,rd,Path,np,V,D,EDGEQ,LAGS,enc
from actor437 import mode
NAMES={'active':'自选时机、换试法或普通练习（按成本）','masked':'同样购买原问题，遮住这次读数','alive_only':'同一时刻，仅告知哪边仍在运行','earliest':'同传感量，等待时固定最早+2','random':'随机选可行路线和问题','uncosted':'同模型选总价值，不除以成本','whole':'同一开头后只做整套补练','wait_only':'有机会必等，由模型选时机与传感量','switch_only':'只换一条局部开关边','ordinary':'从一开始就做两次完整实践','repeat':'固定甲乙做两次普通整套补练'}
ACT=['原法','甲','乙','甲乙'];EDGES=['无乙加甲','有乙加甲','无甲加乙','有甲加乙']
def name(q):
 if q<27:return f'等到+{LAGS[q//9]}，'+('两侧状态是否分开' if q%9==8 else f'高侧第{q%9+1}个公开量相对原时刻的变化')
 return ('新扰动：'+EDGES[EDGEQ[q-27]]) if q<29 else ('新扰动：补练'+ACT[q-28])
def obs(q,z):
 if q>=27:
  a,b=D[z];return f'新增目标{a:+d}、损失{b:+d}'
 return ['都已结束','只有低侧还在运行','只有高侧还在运行','都在：读数下降','都在：读数不变/两侧相同','都在：读数上升/两侧不同'][z]
def fmt(a,d=5):return f'{a:+.{d}f}'
def ci(a,d=5):return '未测' if a is None else f'{fmt(a[0],d)} [{fmt(a[1],d)}, {fmt(a[2],d)}]'
def slash(a):return '/'.join(map(str,a))
def main():
 s=rd(HOME/'result.json');a=s['choices']['active'];C=s['comparisons'];n=s['n'];families=s['by_active_route'];train=s['fit'];cal=s['calibration'];x=s['bank'];r=a['routes'];ex=s['examples']
 lines=['# V437｜反馈什么时候值得等？什么时候应该另试，或者直接练？','',f"新的本地任务现场：{n:,}个符合入组的失败案例、{s['roots']:,}个不同起点；均经历了两次真实整套打平。初始失败和两次打平是模型允许看见的历史；后48次只作独立验证，不用于选提名或选权重。各路线均先承诺再买观察，最后提名整套在新扰动亲自试过才留，后续目标与已有能力损失分开。不是追逐地图总体结果。",'','## 实际做了哪些选择？','',f"主方法等待 {r.get('wait',0)} 案、换一个动作试 {r.get('switch',0)} 案、花这一机会练整套 {r.get('whole',0)} 案。共{s['initial_nonlive']}案最初两条路径都已停止，不能再等。等待时动作后+2/+4/+7步的选择为 {slash(families['wait']['lags'])}。这是前瞻选择，不是事后挑分数最好的时刻。",'',f"看到模型自己买的真实进一步读数，比遮掉它，三份完整改法未来净后果负/平/正的预测对数损失改善 {ci(C['masked']['preconfirm_loss_gain'])}（nats，正为好）；最终决策变 {C['masked']['changed_act']} 案，未来更好/更坏/持平 {slash(C['masked']['changed_better_worse_flat'])}，后续净差 {ci(C['masked']['net'])}。每案48次共同验证不当独立任务，区间以起点配对重采样。",'',f"对是否值得而非只看规模：相比从一开始两轮普通整套练习，主方法净差 {ci(C['ordinary']['net'])}，付费步数差（负表示节省）{ci(C['ordinary']['steps'],2)}；相比先看同一开头再只练整套为 {ci(C['whole']['net'])} 与 {ci(C['whole']['steps'],2)}。净收益定义为相对原法多得的目标减去多造的损失，不把省步骤硬换算成游戏分。",'','## 为什么要区分“预报成真”和“决策变好”','',f"在未看进一步读数前，模型给三种猜想（焦点完整候选将来比原法更坏/持平/更好）各自列出这次应看到什么。正反两假设把**不同读数排为最可能**的有 {a['hypotheses_distinct_modal']}/{n} 案。用之后48次实践检验这些预言，比无区别地预报读数的对数增益 {ci(a['signal_gain'])}；仅在后来净后果不平时，分辨好与坏的额外增益 {ci(a['signed_given_nonzero'])}。这等价于真实读数对一个事先声明的未来问题带来的后验预测改善，不是对隐藏真因的命中率。",'','|主方法本身选的路线|案例/起点|获读数后，相比遮住，三份方案方向损失改善|预言对未来焦点问题的增益|同案实际决策更好/差|新增步骤/案|','|---|---:|---:|---:|---:|---:|']
 for fam,title in [('wait','等待'),('switch','另试局部动作'),('whole','整套实践')]:
  d=families[fam];lines.append(f"|{title}|{d['n']}/{d['roots']}|{ci(d['signed_mask'])}|{ci(d['probe_gain'])}|{slash(d['help_hurt'])}|{ci(d['trial_steps'],1)}|")
 lines+=['','上述按路线是模型现实自选的子集，三行不可当随机分派的路径优劣。模型也可能选择等待却等不到新的公开传感量。主动臂与只看后续存活/结束、以及同传感量固定最早读取分别做同案对照。','','## 成本与效果分开看','','|组|等/换/练|采用 原法/甲/乙/甲乙|实际采纳/后来为好的提名|实际误收/后来为差的提名|新增目标/损失|净差|平均付费步数|','|---|---|---|---|---|---|---:|---:|']
 for k,v in s['choices'].items():
  r=v['routes'];lines.append(f"|{NAMES[k]}|{slash([r.get(i,0) for i in ('wait','switch','whole')])}|{slash(v['acts'])}|{v['pos_keep']}/{v['pos']}|{v['neg_keep']}/{v['neg']}|{fmt(v['g'])}/{fmt(v['l'])}|{fmt(v['net'])}|{v['paid']:.2f}|")
 lines+=['','“好、差”只指锁定后48次相对原法平均净后果的符号，不用于训练和挑选。普通部署、局部干预和参照的实际运行步全部收费，提前停止的路径不伪装成跑完；因此不同组真实费用不完全相等。按组的部分路径、完整实践次数及独立评估计数详见JSON。','','|主方法减对照|后48次净差（描述性95%）|付费环境步差|改变的决策更优/更差/持平|三份方案试验后的预测损失改善|','|---|---|---|---|---|']
 for k,v in C.items():lines.append(f"|{NAMES[k]}|{ci(v['net'])}|{ci(v['steps'],2)}|{slash(v['changed_better_worse_flat'])}|{ci(v.get('preconfirm_loss_gain'))}|")
 lines+=['','## 实例（只作说明）','']
 for k,e in ex.items():
  t=e['ticket'];q=t['q'];z=e['z'];ax=e['decisions']['active'];mx=e['decisions']['masked'];fv=t['focus'];lines.append(f"- **{k}**，起点 {e['root']}，最初在“{EDGES[e['d']]}”上开始。买“{name(q)}”；实际读到“{obs(q,z)}”。预言若{ACT[fv]}今后更坏/相同/更好，看到这条读数的概率分别为 {slash([round(v,3) for v in e['contrast']])}；该候选后来48次实际更坏/平/好为 {slash(e['held_focus'])}。有读数/遮读数最终保留{ACT[ax[3]]}/{ACT[mx[3]]}，四种程序相对原法的[新增目标,损失]总差为 {e['held_totals']}。")
 lines+=['','## 数据、训练与边界','',f"V435、V436的旧盲测轨迹这次只当历史：{x['raw']['435']}+{x['raw']['436']}个案例；另实际采集{x['raw']['fresh']}个新失败，各取32种实测扰动。去重后{x['roots']}个起点，历史记忆训练/开发/校准{x['train']}/{x['dev']}/{x['cal']}，与新现场起点交集为零。模型通过在其他起点预报尚未见过的事实学相似性；不接人工原因标签。两次训练并行，墙钟{(train['end']-train['start'])/60:.2f}分钟，并非将时间相加当墙钟。",'','|成员|参数|实际优化分钟|步数|初始开发损失|1/5/15/30分钟开发损失|选中分钟|','|---|---:|---:|---:|---:|---|---:|']
 for f in train['members']:
  z=f['rows'];lines.append(f"|{z[0]['rep']+1}|{f['params']}|{z[-1]['active']/60:.2f}|{z[-1]['steps']:,}|{f['initial']:.5f}|{slash([round(k['dev'],5) for k in z])}|{f['selected']['target']/60:.0f}|")
 k=cal['selected'];lines+=['',f"直接经验的强度以另留{cal['roots']}个起点校准，κ={k if k is not None else '∞'}。历史新发生的完整模拟 {s['hist_counts']['native_episodes']:,} 条/{s['hist_counts']['native_steps']:,} 步；新现场含入组与锁定后的盲测，完整模拟{ s['counts']['native_episodes']:,} 条/{s['counts']['native_steps']:,}步，另有真正可暂停的局部路径{s['counts']['live_prefix_paths']:,}条/{s['counts']['live_prefix_steps']:,}步。共享实试的物理开销与各组逻辑付费分别记录，不把多个读数当多份独立证据。",'','研究限制：合法传感量、观测时机和候选程序是有限菜单；模型学会分配实验的条件不等于它能自主发明一般因果理论。当前改变的是调查、判断和最后保留的程序，而不是在独立现场反向更新网络。没有逐回合计算若整天使用某方法的总体收益。','','[事前方案](PROTOCOL.md) · [数学模型](MATH.md) · [时机与过程对照](PROCESS_CONTROLS.md) · [原始统计](result.json) · [逐案回读](field/readback.json)']
 w=rd(HOME/'within_or_later.json');v=w['actually_waited'];allw=w['all_preferred_wait'];pos=lines.index('## 数据、训练与边界');lines[pos:pos]=['## 一条读数能不能从这一局迁移到下一局？','',f"对主方法选择等待且在48次新扰动中找到至少两条同初始条件的{v['cases']}案（{v['roots']}个起点，{v['pairs']:,}对验证），将第一条轨迹的实际读数用于三个相同目标的预报。与不看该读数相比，用同轨迹规律预测它**本局**的净后果，预测损失改善 {ci(v['same_tape'])}；照搬这个规律预测**下一条独立轨迹**为 {ci(v['copy_to_next'])}；仅用它调整哪些历史任务相似、不假设下局也观察到这个读数为 {ci(v['transfer_to_next'])}。后者比照搬好 {ci(v['transfer_minus_copy'])}，但不能因此说它比不读好。所有可等待且有足够验证的{allw['cases']}案结论见[同局/跨局独立判读](within_or_later.json)。这些数是预报的对数损失改善，不是新部署策略的回报。",'']
 lines+=['','## 日志说明','', '首版回读发现部分早时刻快照共用了稍晚的公开字典。保留原始失败，按当时独立记录的停止步重算了每份实际发给模型的读数；没重跑训练或环境。[影响范围、核对和读取方法](CAPTURE_NOTE.md)。']
 if (HOME/'reliability_followup'/'RESULT.md').exists():lines+=['','## 发现问题后的独立附试','', '完整主试固定后才提出分层校准，另用不重叠的新起点比较同选法改读法、再改选法与强普通补练。不与主试合池。[附试结果与科学边界](reliability_followup/RESULT.md)。']
 (HOME/'RESULT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()

