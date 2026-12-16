"""Render primary measurements, all comparisons kept. Narrative interpretation is recorded separately."""
from pathlib import Path
import sys,json
from statistics import mean
P=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_bytes())
def main():
 run=P/sys.argv[1];dest=P/sys.argv[2];s=load(dest/'summary.json');z=load(dest/'mechanism.json');t=load(run/'exit.json');pct=lambda x:f'{x*100:.2f}%'
 met=s['role_means'];sm=s['role_sums'];blind=s['blind'];n=blind['eligible'];ds=s['sources'];ke={'plain':'原样重放','random':'随机重组','rule':'相似条件/相异结果启发式','learned':'由后续反馈学习如何配课','none':'只用共同基础，没有本波练习'}
 lines=['# V407｜同样的历史，怎样练习才有助于下一次调查？','', '实测环境是已有的热过程调度仿真，不是游戏、语言模型问答或外部设备。先锁定16条亲历，再遇到新任务。各临时学生看相同资料、相同尺寸的离线更新、相同可执行操作、同样一次调查和一次整套实试；无新课是尺度而非等更新量强对照。教学材料只由真实历史的均值和差构造，绝不将想象结果作为事实。','',
 f'**训练。** {len(ds)}个模拟来源并行、各2条相关经历线；每源正式教学 {min(i["sec"] for i in ds):.1f}–{max(i["sec"] for i in ds):.1f} 秒。加上初始材料准备和随后冻结盲测，整场墙钟 {t["wall"]/60:.2f} 分钟。原学习头用 {z["historical"]["warm_failures"]:,} 条旧失败，练习库另外 {z["historical"]["course_bank_failures"]:,} 条。新训练覆盖 {sum(a["counts"]["practice"]["roots"] for a in t["workers"]):,} 个首局任务；其中 {s["teaching"]["assignments"]:,} 个失败做了随机分课、同根重放对照和独立考题，并真的更新出题权重。相对原样重放的单任务教学目标为正 {s["teaching"]["positive"]:,}、负 {s["teaching"]["negative"]:,}、数值相同 {s["teaching"]["zero"]:,}（判相同容差 1e-12）。',
 f'**检验。** 出题器冻结后共 {blind["roots"]:,} 个首局任务，{blind["failed"]:,} 个自然失败，{n:,} 个有足够合法操作进入调查；初局已达标的 {blind["roots"]-blind["failed"]:,} 个不额外诊断。跨过初次试验和整套验收，才对独立第五种操作另做三种新扰动的回访。下表均按进入调查的失败根等权，3次扰动为同一根的重复而非独立样本。','',
 '|处理同一批历史的方法|调查前考题误差|调查后考题误差↓|留用改法（根）|回访目标达成|留用策略相对原方案的效用差|','|---|---:|---:|---:|---:|---:|']
 for k in ('plain','random','rule','learned','none'):
  a=met[k];lines.append(f'|{ke[k]}|{a["pre"]:.5f}|{a["post"]:.5f}|{int(sm[k]["keep"])}|{pct(a["goal"])}|{a["gain"]:+.6f}|')
 lines+=['','误差是预测4类实测可见结果的 Brier（各类别的概率误差平方和，0最好）；不是失败原因的概率真值。效用是保住参照已达成事项与额外达标的离散收益，不等同于达标率。不留用改法就运行共同的普通程序 B，本轮不改其权重；重放对照和重组学生一样，实际更新自己的预测头、调查、试改。','',
 '|学习配课相对…|考题误差减少（正较好）|按来源等权的误差减少|较好 / 较差 / 相同（根）|调查不同 / 提名不同 / 最终执行不同（根）|回访效用差（正较好）|','|---|---:|---:|---:|---:|---:|']
 for k in ('plain','random','rule','none'):
  a=s['comparisons'][k]
  lines.append(f'|{ke[k]}|{a["brier_gain"]/n:+.6f}|{mean(r["B"][k] for r in ds):+.6f}|{a.get("Bwin",0)} / {a.get("Bloss",0)} / {a.get("Btie",0)}|{a["different_q"]} / {a["different_nom"]} / {a["different_applied"]}|{a["utility_gain"]/n:+.6f}|')
 p=z['roles']['learned'];c=p['sum'];a=p['mean'];u=z['opportunity'];sel=z['courses'];diag=s['course_diagnostics'];help=sm['learned']
 lines+=['','## 反馈具体改变了什么','',
 f'- **选课。** 在 {int(sel["waves"])} 个有案例的“来源×经历线×盲波”中，学习器选的课有 {sel.get("chosen_above_uniform",0)} 波好于同波六门课的精确均值，{sel.get("chosen_below_uniform",0)} 波低于均值，{sel.get("chosen_best_wave",0)} 波选到这批人上误差最低的一门（含并列）。按根加权，精确均匀课程平均误差减去学习器误差为 {diag["mean_minus_learn"]:+.6f}。这是全部六个隔离学生独立行动后做的观察，盲测结果不反哺选择。',
 f'- **查一次，能否帮助判断别的操作？** 学习组的查前→查后平均误差改善 {a["pre_post_improvement"]:+.6f}；{int(c.get("toward",0))} 根更准，{int(c.get("away",0))} 根更差，{int(c.get("stationary",0))} 根近似未变。拆成朝真实考题方向的项 {a["alignment"]:+.6f} 减去改动幅度代价 {a["shift_cost"]:.6f}。学到的出题器并非已发现真正原因，也不能把证据从任何一项操作无条件推给别的操作。',
 f'- **能否改变真实行动？** 学习组看了调查后，{int(c["info_changed_nom"])} 根的整套提名不同于同一模型未看结果时的提名；{int(help["keep"])} 根在新扰动上实试通过。到另三次回访，{int(help["help"])} 根相对原方案净受益、{int(help["harm"])} 根净受损、{int(help["flat_keep"])} 根虽留用但回访净效用相同。另外，在未留用的案例中，{int(c["offered_helps_denied"])} 根所提改法在新扰动平均有效却没通过那一次验收。',
 f'- **区分没机会与没用好机会。** {u["has_help"]}/{n} 根的四项可选改法里，至少一项在三次回访上比原方案好。它们是事后候选上限，不是模型提前能用的知识；{int(c["could_help_not_nominated"])} 根有这种机会但学习器提名的操作无净改善。不能因关卡简单、终局不变或初始强对照就断言所有差异都来自它们。','',
 '## 来源分解','', '|来源|亲试教学条数|盲测失败调查|学习配课对重放：误差减少|对随机重组：误差减少|对重放：实际效用差|','|---:|---:|---:|---:|---:|---:|']
 for q in ds:lines.append(f'|{q["i"]}|{q["teach"]}|{q["n"]}|{q["B"]["plain"]:+.6f}|{q["B"]["random"]:+.6f}|{q["U"]["plain"]:+.6f}|')
 lines+=['','## 计费和边界','',
 f'- 每个参与调查的在线学生支付一次诊断和一次确认，每次「原程序＋改法＋参照」，共6个回合，另计共同首局及参照。每个失败平均这6个回合实际用步：原样重放 {met["plain"]["probe_cost"]:.2f}，随机重组 {met["random"]["probe_cost"]:.2f}，学习配课 {met["learned"]["probe_cost"]:.2f}。相同行动次数不等于相同步数。教学与旁观评估不是部署的免费能力。',
 f'- 模拟器按真实共享缓存去重、含独立考题及参照：教学 {s["native"]["practice"]["episodes"]:,} 回合 / {s["native"]["practice"]["steps"]:,} 步；盲测 {s["native"]["blind"]["episodes"]:,} 回合 / {s["native"]["blind"]["steps"]:,} 步。上游场景筛选另记于 summary.json；同根对照不复制收费。每源得到相同时间和固定每波预算，不同来源吞吐量不相同。',
 '- 研究者仍规定了两种解释、操作语言、一次调查和验收方式；模型学的是这些真实材料如何编排，而不是自由发明新课程、新原因或永久改写通用策略。没有用论文的随机专家/LoRA，也没有测长期未使用后的记忆保持。不能据此说总是比 RL 强、学习时间缩短，或印证完整 SLEEP。','',
 '数据位置：每源及其过程核对见正式 audit_by_source.json；角色、来源、环境成本见 summary.json；方向和候选机会见 mechanism.json；每波原始轨迹、签发记录在 formal1/capture。小预检审阅曾把 Windows 路径按斜杠拆错，留下 KeyError 及当时脚本；仅修正审阅器读文件名，未重跑训练、未替换任何环境结果。']
 with (P/sys.argv[3]).open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
if __name__=='__main__':main()

