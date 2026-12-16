from report420 import *
NAMES=dict(new='V420 读真实回执',old='V418 冻结读法（V419 同一提问）',new_mask='V420 实试，屏蔽最后回执',old_mask='V418 实试，屏蔽最后回执',empirical='仅实际尝试的实测均值',conjugate='旧先验＋单一伪样本量收缩',newprior_olddelta='新先验＋旧更新量',oldprior_newdelta='旧先验＋新更新量',old_stop='公共参考：首试后旧决定',new_stop='首试后新先验，不实际购买第二试（诊断）')
ST=dict(old_unresponsive='旧表无论如何都保留原停止行动',old_responsive='旧表至少一种可能回执可改变停止行动',same_candidate_sign_reversal='同一整条改法，两次终局差异号',same_negative_then_positive='同一改法，先负后正',same_positive_then_negative='同一改法，先正后负',second_receipt_tied='第二张实试终局差为零')
def fm(x):return f'{x:+.6f}'
def go(o):
 z=read(o/'result.json');p=z['practice'];q=z['fit'];b=z['blind'];a=b['counts'];l=['# V420｜完整对照与实践成本','', '本实验只改变读法。每个获票案例，V419 选定同一份完整候选，所有主对照共享实际发生的每一步及同一个回执；第二试未被选中的候选不生成在线回执。两种候选只在行动锁定之后才用同一批32个新扰动分别检验。效用按保留已达到的参考条件并额外达到目标给分，计为原环境定义的有符号终局差，不是胜率。','',f"新环境练习 {p['wall']/60:.2f} 分钟，{p['counts']['ordinary']:,} 个普通首局，{p['counts']['study']:,} 个成对观察与后续评价的案例，{p['counts']['paid_wholes']:,} 次实际选定问题的完整试训和 {p['counts']['future_wholes']:,} 次整条候选的独立未来检验。各来源窗数 {p['windows']}。训练使用 {q['train_new']:,} 个本次练习和 {q['train_archive']:,} 个旧练习，不包含上轮盲测；合计 {q['train']:,} 个，其中 {q['train_funded']:,} 个本会获票。另在 {q['validation']:,} 个独立整窗的新获票练习案例选型。两次初始化的选中轮数 {[r['epoch'] for r in z['models']]}，每个网络 {z['models'][0]['params']:,} 个本轮可训练参数，各自优化 {[r['steps'] for r in z['models']]} 步，纯拟合与验证 {q['fit_seconds']/60:.2f} 分钟（含数据读入的整个拟合流程 {q['wall']/60:.2f} 分钟）。单参数收缩的留出选型 κ={q['conjugate']['kappa']}。",'',f"盲测 {len(b['source_denominators'])} 来源，{a['ordinary']:,} 个普通首局，{a['failed']:,} 个失败，{a['eligible']:,} 个进入调查。未决/已有支持实际获票 {a['funded0']:,}/{a['funded1']:,}。主试 t4，t5..7 各自独立回到同样历史；不是给模型多三次尝试。环境盲测 {b['wall']/60:.2f} 分钟，连同后台比较与未来检验实际 {b['physical']['episodes']:,} 回合、{b['physical']['steps']:,} 步。公共前缀（原局与参考、三次初步实践、第一次完整追加试验）分别 {b['common_steps']['ordinary']:,}、{b['common_steps']['three']:,}、{b['common_steps']['common']:,} 步。各层的主试额外步数列在下面。"]
 for key,label in [('open','原先未决'),('supported','原先已有支持')]:
  a=z['results'][key];l+=['',f"## {label}：{a['n']:,} 个获票案 / {a['eligible']:,} 个可调查案",'']
  if not a['n']:l+=['本层无票，不填零。'];continue
  l+=[f"以下各读法使用完全相同的 {a['n']:,} 张主试票，共 {a['paid_steps']:,} 环境步。停止对照不花这次成本。相对收益零点是同一旧模型在共同首试之后已作的决定。未获票者诸策略行动不变，整层增量为零，不虚构绝对成绩。",'','|读法|主试增量 / 获票案|主试增量 / 可调查案|四扰动平均增量 / 获票案|最终采用候选的主试案数|','|---|---:|---:|---:|---:|']
  for m in ('new','old','conjugate','empirical','new_mask','old_mask','newprior_olddelta','oldprior_newdelta','old_stop','new_stop'):
   v=a['arms'][m];l+=[f"|{NAMES[m]}|{fm(v['primary_vs_old_stop_funded'])}|{fm(v['primary_vs_old_stop_eligible'])}|{fm(v['four_vs_old_stop_funded'])}|{v['retained_candidate']}|"]
  l+=['','**读反馈对预测是否有帮助**：比较看回执前后对同一批未来后果的均方误差。预测对象是被试的完整改法或两个候选的未来均值；较小为好。‘读的贡献’=前−后，为正才改善。32次未来是对同案均值的有限测量，不是32个独立学习者。','', '|读法|被试项：前 MSE|被试项：后 MSE|读的贡献|两项平均：读的贡献|未来分布读后对数损失|','|---|---:|---:|---:|---:|---:|']
  for m in ('new','old','conjugate','empirical','newprior_olddelta','oldprior_newdelta'):
   x=a['forecast'][m];v=x['queried'];ll=f"{x['future_logloss_read']:.6f}" if 'future_logloss_read' in x else '—';l+=[f"|{NAMES[m]}|{v['pre_mse']:.6f}|{v['read_mse']:.6f}|{fm(v['read_gain'])}|{fm(x['both']['read_gain'])}|{ll}|"]
  l+=['','**同案实际决策对比（主试）**。最好指在当时合法选择中，32个未来扰动的实测均值并列或独自最好；不是全环境真实最优。','', '|对比|改变最终行动|更好/更差/持平|原来不是最好→现在最好|原来最好→现在不再最好|主试差/有票案|四扰动差/有票案|','|---|---:|---:|---:|---:|---:|---:|']
  for m,bm in [('new','old'),('new','new_mask'),('old','old_mask'),('new','empirical'),('new','conjugate'),('new','newprior_olddelta'),('oldprior_newdelta','old'),('new_mask','old_mask')]:
   v=a['comparisons'][m+'_vs_'+bm];c=v['counts'];l+=[f"|{NAMES[m]} − {NAMES[bm]}|{v['different_action']}|{c['better']}/{c['worse']}/{c['equal']}|{v['was_not_best_now_best']}|{v['was_best_now_not']}|{fm(v['primary_mean'])}|{fm(v['four_mean'])}|"]
  v=a['comparisons']['new_vs_old'];l+=['',f"主试及三个独立扰动，V420−原读法每有票案依次 {', '.join(fm(x) for x in v['replications'])}；主试以未来两个16次块分开评估，差为 {', '.join(fm(x) for x in v['future_halves'])}。按来源分开的主试总差（不是均值）{[(s['i'],round(s['sum'],5)) for s in v['sources']]}。",'','|事前定义的子集（可能重叠）|获票案|相对旧读法：更好/更差/平|V420−旧读法：效用差/案|V420读−屏蔽：效用差/案|V420读：被试项 MSE 改善|旧读法读：被试项 MSE 改善|','|---|---:|---:|---:|---:|---:|---:|']
  for name,h in a['strata'].items():
   if not h['n']:l+=[f"|{ST[name]}|0|—|—|—|—|—|"];continue
   v=h['new_vs_old'];c=v['counts'];l+=[f"|{ST[name]}|{h['n']}|{c['better']}/{c['worse']}/{c['equal']}|{fm(v['primary_mean'])}|{fm(h['new_vs_new_mask']['primary_mean'])}|{fm(h['forecast']['new']['read_gain'])}|{fm(h['forecast']['old']['read_gain'])}|"]
 l+=['','## 解释边界','','改得多不是目的，单次改得更好也不能证明找到唯一原因。训练来自模拟环境中真实执行的完整尝试，没有人为“该翻案”标签。这里检验既有两份候选下的反馈读法，不是开放式发明原因、本机长期自我进化或全面超越强化学习。共轭对照、旧读法与负结果均保留。详见 result.json 和原始 capture。']
 (o/'RESULTS.md').write_text('\n'.join(l)+'\n',encoding='utf8')
if __name__=='__main__':go(P20/sys.argv[1])

