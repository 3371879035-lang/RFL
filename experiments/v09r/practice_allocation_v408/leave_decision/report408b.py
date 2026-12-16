from pathlib import Path
import json,sys,statistics
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def main():
 out=P/sys.argv[1];s=j(out/'audited.json');exp=j(out/'export_verified.json');c=s['counts'];t=s['training'];d=s['decisions'];roles=s['roles'];n=c['eligible']
 text=['# V408b｜当历史模型和亲自试验意见不一，谁更值得信？','',
 '一次定向跟进，不是把 V408 的盲测拿来重新训练。8个来源、每个来源两条经历线；先从已完成的训练历史拟合取舍，再用未参与任何拟合或选参的新任务检验。各方法先跑普通程序；前四种方法的第一、第二项整案实试与回执均完全相同，只改最后留下什么。独立评估在所有选择锁定后进行。','',
 f"**训练**：复用 V408 阶段B 的 {t['roots']:,} 个调查根、{t['branches']:,} 个真实分支，出现 {t['disagree']:,} 次不同意见；另4扰动回访中支持模型 {t['model_better']:,}、支持实测 {t['emp_better']:,}、净打平 {t['tie']:,}。每分支权重1/2。这是利用既有实践学决策，不是额外半小时的新采集。", '',
 f"**检验**：{c['ordinary']:,} 个新的普通首局，{n:,} 个失败进入调查，{c['ordinary']-c['failed']:,} 个成功未进入调查。四个给定改法中至少有一项在本次8次配对回访净胜原程序的根有 {d['opportunity']} 个。八次回访不是八个独立来源。效用增量相对于在相同扰动下不改程序；目标达成是另一指标，并非同义。", '',
 '|最后留下哪个已试改法|留用|净益 / 净害 / 留用净平|每个调查根的净效用增量|调查后回访目标达成率|每根在线仿真步数|','|---|---:|---:|---:|---:|---:|']
 names={'model':'原预测判断','empirical':'只按本人两次全案实测','constant':'该来源/经历线上历史平均较好的判断','situated':'按本局证据学习分歧取舍','old_repeat':'旧提名＋固定复试（同预算强对照，实试可不同）'}
 for k in names:
  v=roles[k];text.append(f"|{names[k]}|{v['keep']}|{v['help']} / {v['harm']} / {v['kept_tie']}|{v['gain']/n:+.6f}|{v['goal']/n:.2%}|{v['steps']/n:.2f}|")
 text+=['','## 配对结果：同一新失败，不因最后选得不同而增加试验额度','',
 '|左减右|每个调查根效用差|较好 / 较差 / 持平|8个来源：正 / 负 / 平|来源等权效用差|','|---|---:|---:|---:|---:|']
 for k,v in s['pairs'].items():
  a,b=k.split('-');sw=[r['pairs'][k]['gain']/r['counts']['eligible'] for r in s['sources']];text.append(f"|{names[a]} − {names[b]}|{v['gain']/n:+.6f}|{v['win']} / {v['loss']} / {v['tie']}|{sum(x>0 for x in sw)} / {sum(x<0 for x in sw)} / {sum(x==0 for x in sw)}|{statistics.mean(sw):+.6f}|")
 text+=['','## 分歧是怎么处理的','',f"原判断与本人两次实测在 {d['disagree']}/{n} 个根上给了不同决定；其中模型在8次新扰动后较好 {d['model_wins']} 次、实测较好 {d['empirical_wins']} 次、虽意见不同但回访效用没有差别 {d['disagree']-d['model_wins']-d['empirical_wins']} 次。条件判断在分歧中 {d['situated_took_model_in_disagreement']} 次选择模型；历史常数判断 {d['constant_took_model_in_disagreement']} 次。只看有实际差别的 {d['model_wins']+d['empirical_wins']} 根，条件取舍选中回访较好侧 {d['situated_decisive_correct']} 次，常数 {d['constant_decisive_correct']} 次。选对次数不是平均效用，改错一次的代价可能与改对一次的收益不同。",'',
 '|不同意见的类型（描述性，不用于拟合）|根数|模型事后较好 / 较差 / 平|条件方案站模型 / 站实测|站模型时实际好 / 差 / 平|','|---|---:|---:|---:|---:|']
 buck=defaultdict(Counter);examples={}
 for rr in s['sources']:
  i=rr['i']
  for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
   for k in 'UT':
    for row in j(dp/(k+'_cases.json')):
     if 'q' not in row:continue
     v=row['keep'];M,E,X=[v[z] for z in ('model','empirical','situated')]
     if M==E:continue
     f=lambda a:0. if a<0 else sum(z['y'][str(a)][1] for z in row['future'])/8
     delta=f(M)-f(E);z=buck['模型要改、实测选不改' if E<0 else ('实测要改、模型选不改' if M<0 else '各选一个不同的已试改法')]
     z.update(n=1,mp=int(delta>0),mn=int(delta<0),mt=int(delta==0),m=int(X==M),e=int(X==E),wp=int(X==M and delta>0),wn=int(X==M and delta<0),wt=int(X==M and delta==0))
     if X==M and delta!=0:
      key='模型例外有益' if delta>0 else '模型例外不利'
      if key not in examples:
       examples[key]=dict(i=i,k=k,rt=row['rt'],first=row['opts'][row['a']],first_obs=row['o1'][str(row['a'])],second=row['opts'][row['b']],second_obs=row['o2'][str(row['b'])],M=M,E=E,uy=f(M),ue=f(E))
 for key,z in buck.items():text.append(f"|{key}|{z['n']}|{z['mp']} / {z['mn']} / {z['mt']}|{z['m']} / {z['e']}|{z['wp']} / {z['wn']} / {z['wt']}|")
 text+=['','按来源/波次/经历线的既定顺序列出条件判断选择模型后的首个正例和负例，仅用于追溯，不估计比例：','']
 for key,z in examples.items():text.append(f"- {key}：来源{z['i']}/{z['k']}、任务{z['rt']}。实试操作 {z['first']} / {z['second']}，终局效用差 {z['first_obs'][1]:+g} / {z['second_obs'][1]:+g}；未来八次实际执行，所留模型方案相对普通程序平均 {z['uy']:+.3f}，若按实测则 {z['ue']:+.3f}。")
 text+=['',f"计费：每个调查、每一种方案各9个在线仿真回合，来自诊断和两次整案试验，每次是普通程序B＋改法＋参照。试验的另外一条对照不会透露给本策略。另计首局/共享对照/统一盲评，全新测试共实跑 {s['native']['episodes']:,} 回合、{s['native']['steps']:,} 步。训练和干预保留原始轨迹；事后核算配对效用、真实时序和净平结果。", '',
 f"部署包 `feedback408b.zip` 的解压副本仅用 NumPy，从原始首局轨迹和已经收到的回执重建 {exp['new_held_failures']:,} 个调查的提名、复试/换法及 {exp['replayed_leave_choices']:,} 个最终决定；不再运行环境。", '',
 '限制：这检验的是同一热过程模拟器、相同的8种来源及动作表达，不是新领域迁移；候选语言和试验预算仍由研究者规定，历史给出的是适用条件下的证据而非原因真值。']
 (P/'RESULTS.md').write_text('\n'.join(text)+'\n',encoding='utf8')
if __name__=='__main__':main()

