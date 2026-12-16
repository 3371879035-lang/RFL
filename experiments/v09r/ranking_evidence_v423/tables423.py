from source423 import *
def main():
 o=P23/'exam1';D=read(o/'result.json')['result'];E=read(o/'evidence.json')['result'];h=read(P23/'historical'/'cases.json')['results'];pack=read(o/'portable.json');P=read(P23/'practice1'/'audit.json');tr=read(P23/'practice1'/'exit.json');C=read(o/'audit.json');ex=read(o/'exit.json');f=read(P23/'fit1'/'exit.json')
 def total(z,k):return sum((Counter(r[k]) for r in z['workers']),Counter())
 pc,pn=total(P,'physical'),total(P,'counts');bc,bn=total(C,'physical'),total(C,'counts');sr=read(P23/'bank'/'done.json');L=[];w=L.append;fmt=lambda x:format(x,'+.6f');w('# V423｜让可被实践推翻的猜想预测行动排序');w('');w('## 数据、费用和真实边界')
 w(f"- 记忆档案：V421练习 {sr['roots']:,} 条；两份不同的12次未来分别给排序和收益，互换再平均。另用V422练习 {sum(r['roots'] for r in read(P23/'sample_old'/'done.json')['workers']):,} 条和新练习 {pn['study']:,} 条生成训练/验证。新练习 {pn['ordinary']:,} 个普通开局，实际 {pc['episodes']:,} 局、{pc['steps']:,} 步，墙钟 {tr['wall']/60:.2f} 分钟，各源窗口数 {[a['windows'] for a in tr['workers']]}。物理回合含基准与配对分支，非独立样本数。")
 w(f"- 实际拟合 {f['train_cases']:,} 条案例；窗口留出 {f['val_cases']:,} 条获票案例用于选择轮次，数字根号交集={f['actual_overlap']}。每条案例做3个t4分别重开，不当成3个独立问题。三套神经校准器共同拟合 {f['wall']/60:.2f} 分钟（本地CPU）；每个有 {f['models']['rank']['parameters']:,} 个可训练参数，不含冻结的旧网络/记忆。新练习环境交互和拟合权重是两种时间。")
 w(f"- 新盲测8源×32窗口×两路径，{bn['ordinary']:,} 普通开局、{bn['failed']:,} 失败、{bn['eligible']:,} 可调查；原未决和原已有支持各获票 {bn['funded0']:,}/{bn['funded1']:,}。为测量两项追加实践及32次未来，真实总计 {bc['episodes']:,} 局、{bc['steps']:,} 步，生成 {ex['wall']/60:.2f} 分钟。所有最终行动表先封存；每个方法只读它自己选择的一份验证结果。")
 w('- 效用以独立32次未来的平均值计，非胜率或地图分数。每法有同一张验证票；与不再花票的t4停手列仅作成本不同的共同参考。四个验证扰动分别从同一个t4出发，不是连续四次学习。')
 names=[('new','V423 排序条件'),('old','V422完整强对照'),('newq_old','新问题＋旧读法'),('oldq_new','旧问题＋新读法'),('sameq_mask','同新问题、同终局符号、不看条件'),('sameq_noreceipt','同新问题、遮住整张末次回执'),('sameq_trainedsign','同新问题、独立训练的符号模型'),('sign','符号模型自己选问题'),('sameq_incident','同新问题、新架构、用旧当局条件'),('incident','新架构旧条件自行选问'),('repeat','总重试t4方案＋新读法'),('other','总换试＋新读法'),('sameq_empirical','同新问题＋本案实测均值'),('empirical','均匀补练＋本案实测均值')]
 for label,title in [('open','原未决且获票'),('supported','原已有支持且获票')]:
  d=D[label];w('');w(f"## {title}（{d['n']:,}案）")
  if not d['n']:continue
  w('');w('| 方法 | 收益对t4停手/案 | 末次验证步数 | 新−此法/案 | 行动不同 | 新好/坏/同 |');w('|---|---:|---:|---:|---:|---:|')
  g=d['groups']['all']
  for n,title2 in names:
   a=d['arms'][n];c=g['vs'].get(n);w(f"| {title2} | {fmt(a['vs_t4']['mean'])} | {a['steps']:,} | "+(f"{fmt(c['mean'])} | {c['action_changed']} | {c['better']}/{c['worse']}/{c['equal']} |" if c else '— | — | — |'))
  w('');w('| 事前分组 | 案例 | 旧锁死→新可区分 | 新−旧/案 | 新−同问只看符号/案 | 新−同问整张回执遮住/案 | 单看条件的排序对数改善 |');w('|---|---:|---:|---:|---:|---:|---:|')
  for n,t in [('all','全部'),('joint_surprise','两个旧解释均意外'),('old_locked','旧两问题所有回执都选同一个行动'),('rare_old_locked','共同意外且旧锁死'),('no_direct','该项之前无本案亲试'),('has_direct','该项有本案亲试')]:
   s=d['groups'][n]
   if not s['n']:w(f'| {t} | 0 | — | — | — | — | — |');continue
   w(f"| {t} | {s['n']} | {s['old_locked_now_not']} | {fmt(s['vs']['old']['mean'])} | {fmt(s['vs']['sameq_mask']['mean'])} | {fmt(s['vs']['sameq_noreceipt']['mean'])} | {fmt(s['condition_rank_loggain'])} |")
  w('');w('| 事后对照32次实际均值（非可用真值） | 旧未最佳 | 旧错→新最佳 | 其中遮末次回执不会最佳 / 只遮条件不会最佳 | 旧最佳→新错 | 其中遮末次回执仍最佳 / 只遮条件仍最佳 |');w('|---|---:|---:|---:|---:|---:|')
  for n,t in [('all','全部'),('joint_surprise','共同意外'),('old_locked','旧锁死'),('rare_old_locked','两者交集')]:
   z=E[label][n]
   if not z['n']:continue
   w(f"| {t} | {z['old_wrong']} | {z['fully_corrected']} | {z['corrected_would_not_have_been_best_without_receipt']} / {z['corrected_would_not_have_been_best_without_condition']} | {z['old_best_made_worse']} | {z['harm_was_still_best_without_receipt']} / {z['harm_was_still_best_without_condition']} |")
  w('')
  for n,t in [('old','旧完整政策'),('sameq_mask','同问遮条件'),('sameq_noreceipt','同问遮整张回执'),('sameq_incident','同问同架构旧条件')]:
   s=g['vs'][n];w(f"- 新−{t}：用两半16次未来分别检验 {list(map(lambda v:round(v,6),s['halves']))}；换四个验证扰动分别 {list(map(lambda v:round(v,6),s['four']))}；八来源主验证 {list(map(lambda v:round(v,6),s['by_source'].values()))}。")
  x=g['decomposition'];w(f"- 新旧效用差的加法核算：新模型读入条件 {fmt(x['condition'])} ＋ 看见符号 {fmt(x['symbol'])} ＋ 新模型尚未读最后回执与旧完整模型的差 {fmt(x['prior_question_vs_old'])}。第三项含新先验、问法与旧读法的差，不是反馈本身的净效应。固定新读法只换问法，新−旧问题 {fmt(x['question_only_new_reader'])}。")
  w(f"- 新问题做同一次验证，揭示条件而不仅仅看符号：被试方案的未来均方预测误差改善 {fmt(g['on_tested_action_future_mse_gain'])}（正为更准）。真正终局符号本身在观察到轨迹条件后的预测对数改善 {fmt(g['condition_t5_symbol_loggain'])}，与预测长期排序是不同东西。")
  w(f"- 按同一验证步数总预算的顺序前缀核算：新−旧 {fmt(d['step_cap']['old']['new_minus_ref'])}，新−均匀补练 {fmt(d['step_cap']['empirical']['new_minus_ref'])}。此处不含摊销后的离线学习成本。")
 w('');w('## 两个旧难例，只算历史复查')
 for s in h:
  a=s['actions'];w(f"- 数字编号 {s['id']}，有符号回执 {s['signed']:+d}、实际条件 {bool(s['b'])}；旧和新所问分别 {s['oldq']}/{s['q']}（相对首试编号）。旧/新/只看符号/不看末次回执最终行动 {a['old']}/{a['new']}/{a['sameq_mask']}/{a['sameq_noreceipt']}（−1=不改）。两个完整改法独立未来的两半均值 {s['future_halves']}。")
 w('');w('## 证据与模型');w('- [数学模型](MODEL.md) · [事先方案](PROTOCOL.md) · [盲测汇总](exam1/result.json) · [实收反馈贡献](exam1/evidence.json) · [核对原始轨迹](exam1/audit.json) · [同数据及独立拆分检验](DIAGNOSIS.md) · [训练曲线](fit1/exit.json) · [已知案例](historical/cases.json)。')
 w(f"- [可复演模型包](feedback423.zip)，Python + NumPy，解压执行 `python -B replay423.py`；已在独立临时目录只用所问分支的公开回执复演 {len(pack['replay'])} 条记录，SHA-256 `{pack['sha']}`。")
 (P23/'RESULTS.md').write_text('\n'.join(L)+'\n',encoding='utf8')
if __name__=='__main__':main()
