"""Public, reproducible result tables from completed artifacts; no new training or evaluation."""
from pathlib import Path
import json
E=Path(__file__).resolve().parent
def js(k):return json.loads((E/k).read_bytes())
def delta(x):return ('+' if x>0 else '')+str(x)
def row(*xs):return '| '+' | '.join(map(str,xs))+' |'
def table(head,vals):return [row(*head),row(*(['---']*len(head))),*[row(*v) for v in vals],'']
def mean(m,f):return m[f]/m['n']
def main():
 for a in ('run1','intervene1','stream1','contrast1'):assert js(a+'/exit.json')['complete']
 e=js('run1/exit.json');a=js('run1/readout/summary.json');tr=js('run1/checkpoints/summary.json');I=js('intervene1/readout/summary.json');IC=js('intervene1/summary.json');S=js('stream1/summary.json');X=js('contrast1/summary.json')
 l=['# V391 实测表','8 个控制器来源，各含 U/T 两种既有训练历史；来源内的阶段、探测和重复分支不是新的独立训练样本。热调度任务上的合法改法，不是整场胜率。计分只为辨别行动的后果：保住旧目标并补到指定目标 +1；丢掉原有任一目标 −1；其余 0。','',f"主练习 {e['practice_seconds']:.2f} 秒，{e['waves']} 波；含载入、整套试用和最终评估 {e['wall_seconds']:.2f} 秒。"]
 l+=table(['阶段','去重完整终局路径','终局环境步','额外 t4 预览步','起点筛查（每来源另计）'],[(n,m['native_routes'],m['native_terminal_steps'],m['native_preview_steps'],m['screened']) for n,m in e['totals'].items()])
 l+=['## 1. 整套行动（主试验，未用于筛选模型的三个新面板）'];ls=[]
 for k in 'UT':
  for nm in ('reference','challenger','legacy_case','raw_open','raw_receipt','raw_live','raw_scalar','ret_open','ret_receipt','ret_live','selected'):
   m=a['actions']['blind/'+k+'/'+nm];ls.append([k,nm,m['n'],m['safe_gain'],m['loss'],delta(m['net']),m['submitted_correction']])
 l+=table(['历史','完整策略','机会','保旧又添新','丢旧','净值','提交后续字面请求'],ls)
 l+=['reference 是 V390R 的实际控制器，此时不额外动；challenger 只换第一次动作；open 前置绑定，receipt 加本次收到的执行回执和新默认，live 再加新观测，scalar 用相同信息但只预测净值；raw 是末代提案，ret 是历次整套试用后保留，selected 是独立试用选定。','', '## 2. 给双方同一先手与同一次补救机会'];ls=[]
 for k in 'UT':
  for u in ('reference_first','challenger_first'):
   for vv in ('open','receipt','scalar'):
    tag=f'blind/{k}/raw_live/{u}>raw_{vv}/{u}';m=a['compares'][tag];ls.append([k,u,'live − '+vv,m['changed'],m['better'],m['worse'],m['equal_changed'],delta(m['net'])])
 l+=table(['历史','固定先手','对照','程序指令不同','结局更好','更差','改令但结局同','净差'],ls)
 l+=['指令不同包括碰巧等于当下默认的字面请求；归因比较的是同起点实走的结果，而非单纯是否多动。'];ls=[]
 for k in 'UT':
  for u in ('0','1'):
   m=a['recovery'][k+'/raw_live/'+u];ls.append([k,u,m['terminal_before_fourth'],m['initial_gain_with_loss'],m['tradeoff_reversible'],m['tradeoff_rescued'],m['can_make_safe'],m['made_safe'],m['spoiled_safe']])
 l+=table(['历史','先手槽','第4步前已结束','已补新但丢旧','其中有可保住的动作','实救回','所有可补救机会','其中实际补救','破坏原安全增益'],ls)
 l+=['## 3. 同一批实走终局，0 / 10 / 20 / 30 分钟检查点','以下是各自当时就冻结的整套策略在相同盲测行动表上的精确读数。不按这些数挑模型；不是独立重复训练。'];ls=[]
 for name in ('initial','time_600','time_1200','frozen'):
  for k in 'UT':
   oo=[]
   for role in ('current_open','current_receipt','current_live','retained_live'):
    m=tr['actions'][k+'/'+name+'/'+role];oo.append(delta(m['net']))
   m=tr['actions'][k+'/'+name+'/current_live'];ls.append([k,name,*oo,m['safe'],m['lost'],f"{m['brier']/m['forecasts']:.5f}"])
 l+=table(['历史','检查点','前置承诺','仅回执','即时候选','当时已留','候选保旧添新','候选丢旧','四结局 Brier'],ls)
 l+=['## 4. 模型提出的“何时应换回应”，在两条实际路径上成立吗？','每题先用同根不同早期请求实际走到同一自生规则的两侧，再在两侧各试该规则提出的两种不同动作。只要任一预测方向在该实例上反向，记“有反例”；一侧持平不是严格反转。单个传感器不是唯一被干预的变量。'];ls=[]
 for ph in ('practice','blind'):
  for k in 'UT':
   m=I['tests'].get(ph+'/'+k);n=IC['cost'].get(ph+'/'+k+'/scouted',0);cov=IC['cost'].get(ph+'/'+k+'/cross_any_post',0)
   if m:ls.append([ph,k,n,cov,m['n'],m['both_positive'],m['any_counterexample'],m['both_negative'],m['both_zero'],m['aggregate_positive'],m['both_execution_distinct']])
   else:ls.append([ph,k,n,cov,0,'—','—','—','—','—','—'])
 l+=table(['阶段','历史','查找起点','跨过任一后验分叉','完整四路题','两侧均对','至少一侧相反','两侧都反','两侧都无差','方向和为正','两侧实际执行均不同'],ls);ls=[]
 for k in 'UT':
  for role in ('raw','learned','pooled','child','main','selected','project'):
   m=IC['ordinary']['blind/'+k+'/'+role];ls.append([k,role,m['n'],m['rescued'],m['harmed'],delta(m['net']),m['changed'],m['better'],m['worse']])
 l+=table(['历史','完整策略','普通机会','保旧添新','丢旧','净值','较原提案改令','较原变好','变差'],ls)
 l+=['learned 分条件从实试学改法；pooled 同样经验不分条件；child 是把原解释直接当命令；main 是主训练后实际留用者；selected/project 是新整套试用后局部／与主策略的选择。','', '## 5. 数学修正：在完全相同的 20 分钟经验上，只改变什么值得分叉','原尺度允许按“本来就会失败”分叉；修改后只计算各动作相对维持所改变的结局分布。叶子仍预测完整分布，第一步仍依据实际试过的后续政策。两套在全新起点各自从头实走，单独冻结试用决定。'];ls=[]
 for ph in ('trial','blind'):
  for k in 'UT':
   for role in (('original','relative') if ph=='trial' else ('original','relative','selected')):
    m=X['scores'][ph+'/'+k+'/'+role];ls.append([ph,k,role,m['n'],m['safe'],m['lost'],delta(m['net'])])
 l+=table(['阶段','历史','20 分钟版本','机会','保旧添新','丢旧','净值'],ls);ls=[]
 for k in 'UT':
  m=X['compare']['blind/'+k];ls.append([k,m['changed'],m['better'],m['worse'],delta(m['net']),m['same_first_better'],m['same_first_worse'],delta(m['same_first_net'])])
 l+=table(['历史','改指令','更好','更差','净差','同先手更好','同先手更差','同先手净差'],ls)
 l+=['## 6. 单局只允许走一条路时，能知道什么？','三个随机组只看到自己那条路，前置／即时两组固定同一先手。另有事先抽中的四分之一起点，外部核对员在行动后才补走另两条。下列是保留每个来源、目标组合的四种终局边际频率、但抹去对应关系后的最小/最大可能均值，不是置信区间。linked 行以完全相同的起点和边际频率对照可见配对时的真实净差。'];ls=[]
 for k in 'UT':
  for mode in ('single','linked'):
   m=S['weighted'][k+'/'+mode];ls.append([k,mode,m['n'],m['cells'],*(f"[{m['bounds'][nm][0]:+.4f}, {m['bounds'][nm][1]:+.4f}]" for nm in ('O','L','L-O')),('—' if not m['actual'] else f"{m['actual']['L-O']:+.4f}")])
 l+=table(['历史','数据','单局数/核对起点数','分层数','前置对参照范围','即时对参照范围','即时−前置范围','实际配对差'],ls)
 l+=['## 来源间差异（主盲测，对各自参照的净值）'];ls=[]
 for i in range(8):
  p=js('run1/readout/source_'+str(i)+'.json');ls.append([i,*[delta(p['actions']['blind/'+k+'/'+nm]['net']) for k in 'UT' for nm in ('raw_open','raw_live','ret_live','selected')]])
 l+=table(['来源','U前置','U即时','U保留','U最终','T前置','T即时','T保留','T最终'],ls)
 with (E/'TABLES.md').open('x',encoding='utf-8') as f:f.write('\n'.join(l)+'\n')
if __name__=='__main__':main()
