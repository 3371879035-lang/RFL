from pathlib import Path
import json
from collections import Counter
B=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def main():
 x=read(B/'test1'/'result.json');tr=read(B/'router1'/'training.json');tc=Counter()
 for s in tr['sources']:tc.update(s['n'])
 n=x['n']['eligible'];m=x['metrics'];cp=x['diagnosis'];names=dict(mixed='实试后效+真实经历重排学选择',live='仅向历史真实选择的后效学习',rotated='仅向历史真实扰动重排后的结果学习',constant='按教学期平均后效固定选一路',cross='固定按两种改法关系迁移',self='固定只更新亲试项',common='简易跨项更新，无新关系特征',direct3='三次直接复试同一先验首选',cross_two='关系迁移，只用后两次验收',self_two='仅亲试，只用后两次验收')
 fmt=lambda v:f'{v:+.6f}';lines=['# V410b｜让实践决定这一次要不要迁移','',f'原V410的{tc["roots"]}个盲考失败成为这个**新**选择器的历史训练集，此后不再用其检验本选择器。历史上两条路径实际提名有{tc["live_disagreement"]}次不同，只有{tc["live_consequence_diff"]}次给出不同的实际留用效用；真实经历重排后有{tc["rot_consequence_diff"]}个有区分力的首回执，后者互相关联，不是独立样本。训练期常数选择{"跨项" if tr["mean"]>0 else "只更新亲试项"}。未手写哪种局面必须信哪项。此选择头29个系数，由环境终局反馈拟合。','',f'独立新盲考：{x["n"]["ordinary"]}次首局，{n}次失败调查；其余成功无诊断。每方案三次成对实试。同一整案的首次诊断回报只要与最终提名完全一致，就可计入验收一次；未亲试的不同改法不能借这条记录冒领证据。对照表最后两个标准旧验收不计第一次。所有主动角色在回访之前完成真实提名、亲试及留用。','', '|方案|留用有益 / 有害 / 平|净效用/失败|轮换净效用|回访目标达成|在线试验步数/失败|','|---|---:|---:|---:|---:|---:|']
 for name,z in m.items():lines.append(f"|{names[name]}|{z['help']} / {z['harm']} / {z['kept_tie']}|{fmt(z['u']/n)}|{fmt(z['r']/n)}|{z['goal']/n:.2%}|{z['steps']/n:.2f}|")
 lines+=['','净效用为相对保持原普通程序的改变量；不等于成功率。两个角色相同的提名/实试共享物理执行，不增加每个角色的交互预算。轮换在同根内平均。','', '|比较|实际差|较好 / 较差 / 同|来源正/负/平|轮换差|轮换来源正/负/平|','|---|---:|---:|---:|---:|---:|']
 for key,c in x['pairs'].items():
  a,b=key.split('-');show=lambda v:'/'.join(map(str,v));lines.append(f"|{names[a]} − {names[b]}|{fmt(c['d']/n)}|{c['win']} / {c['loss']} / {c['tie']}|{show(c['source_signs'][0])}|{fmt(c['r']/n)}|{show(c['source_signs'][1])}|")
 best=max(m['cross']['u'],m['self']['u']);bestr=max(m['cross']['r'],m['self']['r'])
 lines+=['','## 选择器有没有真正改变行动？',f'两组在{cp["disagree"]}根给出不同提名；选择器其中{cp["selected_cross"]}次采纳跨项推断、{cp["disagree"]-cp["selected_cross"]}次保持仅亲试项的提名。按本次独立回访实现值，其中固定跨项较好{cp["cross_adv"]}、固定仅亲试较好{cp["self_adv"]}；选择器在这{cp["cross_adv"]+cp["self_adv"]}个有区别的根中选对{cp["correct"]}、选错{cp["wrong"]}。其余分歧不能按对错记功。','',f'若在这些已执行的两条分支之间事后总能挑中较高实际结果（行动者并不能），相对本批较好固定分支的额外空间是{fmt((cp["best_possible"]-best)/n)}/失败；按轮换的首回执条件结果是{fmt((cp["rot_best"]-bestr)/n)}。这只是本对候选和这份数据的事后上界，不是实际可部署策略或所有反馈学习的上限。','',f'轮换的{cp["rot_first"]}个相关首回执中，两组提名分歧{cp["rot_disagree"]}次，选跨项{cp["rot_selected_cross"]}次；其中跨项/仅亲试的轮换后果不同者{cp["rot_cross_adv"]+cp["rot_self_adv"]}次，选择器判中{cp["rot_correct"]}次。不是新增这么多独立考题。','', '## 新任务中的具体一例（每类依来源和顺序取首例）']
 ex={}
 for z in x['sources']:
  for key,e in z['examples'].items():ex.setdefault(key,e)
 for k,e in ex.items():lines.append(f"- {k}：来源 {e['source']}/{e['k']}，根 {e['rt']}。探问 {e['query']} 的回执 {e['actual']}，预测跨项相对仅亲试价值 {e['predicted_gap']:+.4f}；实际选择 {e['picked']}。候选分别 {e['cross']} / {e['self']}，两次额外整案试验分别 {e['cross_trials']} / {e['self_trials']}；最后在8次独立回访的两条留用策略净效用 {e['returns'][0]:+.3f} / {e['returns'][1]:+.3f}。")
 lines+=['',f'盲考与评分全体共实际 {x["cost"]["episodes"]:,} 回合 / {x["cost"]["steps"]:,} 步，源选择与预筛另记 test1/exit.json。此层没有重训底层模型。实际轨迹重排可以提供模型未实际选择过的试验顺序，但原始后果必须真跑过；不能把重排当证据翻倍，也不是复现某篇SLEEP或DreamRSI论文。','']
 with (B/'RESULTS.md').open('x',encoding='utf8') as f:f.write('\n'.join(lines))
 print('\n'.join(lines[:18]))
if __name__=='__main__':main()

