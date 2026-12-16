from pathlib import Path
import json,sys
from statistics import mean
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def cases(run,ids):
 show={}
 for i in ids:
  for d in sorted((run/'capture'/str(i)).glob('*_blind')):
   for k in 'UT':
    for r in j(d/(k+'_cases.json')):
     if 'q' not in r:continue
     a,b=r['plan']['adaptive'];keep=r['keep']['adaptive'];x=r['opts']
     val=lambda jj:sum(q['y'][str(jj)][1] for q in r['future'])/len(r['future']) if jj!=-1 else 0
     u=val(keep);vR=val(r['keep']['repeat']);vS=val(r['keep']['switch']);obs=r['o1'][str(a)];other=r['alt']['full'];best=max(vR,vS)
     tags=[('复试救回',a==b and keep==a and obs[1]<=0 and u>0),('另试挽回',a!=b and keep==b and u>0 and u>vR),('自选走错',u<best)]
     for tag,yes in tags:
      if yes and tag not in show:show[tag]=dict(source=i,track=k,wave=d.name,root=r['rt'],diagnostic={'operation':x[r['q']],'observed':r['o0']},first={'operation':x[a],'observed':obs},second={'operation':x[b],'observed':r['o2'][str(b)]},alternative=x[other],repeat=bool(a==b),kept=x[keep] if keep>=0 else None,selected_future=u,repeat_future=vR,switch_future=vS,return_forecast=r['alloc']['full'])
 return show
def main():
 run=P/sys.argv[1];aud=P/sys.argv[2];aux=P/sys.argv[3];dest=P/sys.argv[4];s=j(aud/'summary.json');se=j(aux/'results.json');src=j(aud/'sources.json');ids=[e['i'] for e in src];n=s['counts']['blind']['eligible'];router=s['router'];M=s['role_means'];T=s['role_total'];c=s['counts'];C=s['comparisons'];half=se['stability'];nom=se['nomination'];names=dict(old_once='旧提名，只验一次（低预算）',old_repeat='旧提名，固定复试/按两次实测留用',new_empirical='新提名，固定复试/按两次实测留用',repeat='新提名与学习留用，固定复试',switch='同上，固定另试',coin='同上，公平硬币分配',constant='同上，该来源训练中更好的一种固定分配',adaptive='根据本局两次真实回执自选',end_only='自选，但只读现场终局差而不读事件类别')
 lines=['# V408｜从终局反馈中学习：先试哪个改法，第二个机会怎么用？','',f'本地真实热过程仿真（不是外部设备、游戏或LLM训练）。每个新首局都实际运行相同普通程序B。只有未达目标时才开始诊断；改法必须是本局实际见过的请求替换。旧环境的普通程序、候选表达语言、第一次查询及八组共同来源保持不变。新模型学习的对象是：**已看见这些事实以后，哪种整套试验有望在不同扰动下带来收益，以及复试/换法哪种更可能改进最终留用选择。**','',
 f'8个模拟来源各自并行训练，先学习实际改法价值，再冻结它并实跑两种预算分配学习用法。实际每源两段合计 {min(e["seconds"]["practice"]+e["seconds"]["trial"] for e in src)/60:.2f}–{max(e["seconds"]["practice"]+e["seconds"]["trial"] for e in src)/60:.2f} 分钟；包括设备和旧模型准备、8次独立扰动盲回访在内，整轮墙钟 {s["wall"]/60:.2f} 分钟。A段 {c["practice"]["ordinary"]:,} 首局 / {c["practice"]["eligible"]:,} 个失败教新提名/留用；B段另 {c["trial"]["ordinary"]:,} 首局 / {c["trial"]["eligible"]:,} 个失败，用真复试与真另试的后续终局差教分配。零差/不利分支均入账。共同全信息教学开销与单个行动者费用不混用。',
 f'最终冻结盲测 {c["blind"]["ordinary"]:,} 个新首局，其中 {n:,} 次进入失败调查，{c["blind"]["ordinary"]-c["blind"]["failed"]:,} 次首局达标且没有失败调查。下表分母是进入调查的同一批失败，而不是全场成功率。相同根的8次回访不是8份独立样本。','',
 '|怎样挑改法/使用下一次试验|首项回访净益（根）|两次许可内覆盖有益项|留用|回访净益 / 净害 / 留用净平|回访效用增量 vs B ↑|回访目标达成|复试占比|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for key in names:
  m=M[key];v=T[key];rep='—' if key=='old_once' else f'{100*m["branch_repeats"]:.1f}%'
  lines.append(f'|{names[key]}|{v["first_hit"]}|{v["covered"]}|{v["kept"]}|{v["help"]} / {v["harm"]} / {v["kept_flat"]}|{m["gain"]:+.6f}|{100*m["goal"]:.2f}%|{rep}|')
 lines+=['','净益/害指与同根同扰动保持B相比，8次后续独立回访效用差的平均符号；不是根据第一场试验给失败归责。留用必须已亲自整套试过，模型可在一次无改善后继续试，所有组都可保留B。','',
 '## 把“提对、覆盖、留下”和预算分开',
 f'- 事后遍历四项，{T["adaptive"]["opportunity"]}/{n} 个失败至少有一种候选在8次回访均值上比B好。自选策略首个整套提名命中 {T["adaptive"]["first_hit"]} 个，第二次机会后覆盖 {T["adaptive"]["covered"]} 个，留下并真正净受益 {T["adaptive"]["help"]} 个；有候选却两次都未覆盖 {T["adaptive"]["miss_selection"]} 个、已覆盖却没得到净收益 {T["adaptive"]["miss_retention"]} 个。首个实试没有正收益但最终留用同项且有净益 {T["adaptive"]["first_nonpositive_recovered"]} 个。','',
 '|等预算分解（左减右）|每根效用差|较好 / 较差 / 打平|首项命中数差|来源等权平均差|正 / 负 / 持平来源|','|---|---:|---:|---:|---:|---:|']
 for pair,v in C.items():
  x,z=pair.split('-');aa=[r['pairs'][pair]['gain']/r['pairs'][pair]['n'] for r in src];pos=sum(a>0 for a in aa);neg=sum(a<0 for a in aa)
  lines.append(f'|{names[x]} − {names[z]}'+('（预算不同）' if z=='old_once' else '')+f'|{v["gain"]/n:+.6f}|{v["win"]} / {v["loss"]} / {v["tie"]}|{v["first_hit"]:+d}|{mean(aa):+.6f}|{pos} / {neg} / {len(aa)-pos-neg}|')
 lines+=['','## 学到了本局反馈，还是过去操作的平均规律？',
 '训练量相同的影子对照保留本局初始失败和查询身份，屏蔽本局实际查询/实试结果；先签发提名，再从已经付费的四项完整盲回访中评分。它没有实际收到自己假定提名后的验收，故只报告提名，不能声称最终留用效果。','',
 '|首项提名者|提名回访净益（根）|提名回访净害（根）|若直接用首项，效用差 vs B|相对屏蔽本局回执，提名改变|提名更好 / 更差|','|---|---:|---:|---:|---:|---:|']
 for key,la in [('old','旧法'),('masked','新训：屏蔽本局回执结果'),('end','新训：读现场终局，不读过程类别'),('full','新训：读完整现场反馈')]:
  v=nom[key];lines.append(f'|{la}|{v["positive"]}|{v["negative"]}|{v["u"]/n:+.6f}|{v["changed_vs_mask"]}|{v["win_vs_mask"]} / {v["loss_vs_mask"]}|')
 lines+=['','## 什么时候复试，什么时候另试？',
 f'- 相同提名与留用器的两个实跑分支在 {router["repeat_better"]} 个根上复试较好，在 {router["switch_better"]} 个根上另试较好，在 {router["tie"]} 个根上终局效用打平。仅在有差的 {router["repeat_better"]+router["switch_better"]} 个根中，自选挑中实际较好分支 {router["decisive_correct"]} 次，训练期确定的常数分配 {router["global_correct"]} 次。按根均值，自选相对公平随机两分支的精确期望 {router["adapt_minus_exact_coin"]/n:+.6f}；事后全知相对常数还有 {router["headroom_above_fixed"]/n:+.6f} 空间（不是可用策略）。',
 f'- 分半复核：在奇数4次扰动里 {half["odd_possible"]} 根有正候选，按这半数据挑出的最佳项在偶数4次仍为正 {half.get("odd_winner_reproduced",0)} 根；有同一项在两半都为正的根 {half["same_pos_both"]} 个。两政策在奇数半有差 {half["odd_decisive"]} 根，其中偶数半同向 {half["odd_even_same"]}、反向 {half["odd_even_opposite"]}、打平 {half["odd_decisive_even_ties"]}。自选减常数的平均效用差，在两半分别为 {half["adaptive_minus_constant_odd"]/n:+.6f}、{half["adaptive_minus_constant_even"]/n:+.6f}。不能把“单局最好”当作真实因果标签。','',
 '## 来源差异与实际成本','', '|来源|A段教学失败|B段分叉教学失败|盲测调查|新提名 vs 旧提名：等经验门控效用差|自选 vs 常数效用差|自选覆盖 / 回访净益 / 净害|','|---:|---:|---:|---:|---:|---:|---:|']
 for z in src:
  nn=z['counts']['blind']['eligible'];a=z['roles']['adaptive'];lines.append(f'|{z["i"]}|{z["counts"]["practice"]["eligible"]}|{z["counts"]["trial"]["eligible"]}|{nn}|{z["pairs"]["new_empirical-old_repeat"]["gain"]/nn:+.6f}|{z["pairs"]["adaptive-constant"]["gain"]/nn:+.6f}|{a["covered"]} / {a["help"]} / {a["harm"]}|')
 lines+=['',f'- 一名等预算行动者每个调查根实际收到9个仿真回合（诊断、首项整套试、复试或另试，每次B＋改法＋参照），自选平均 {M["adaptive"]["online_steps"]:.2f} 步，固定复试 {M["repeat"]["online_steps"]:.2f} 步。低预算旧一次验收组是6回合、{M["old_once"]["online_steps"]:.2f} 步。共同首局与事后独立评估另计，不宣称更少交互或本体通用成长。']
 for ph in ('practice','trial','blind'):
  v=s['native'][ph];lines.append(f'- {ph}：模拟器执行按物理缓存去重 {v["episodes"]:,} 回合、{v["steps"]:,} 步（含诊断、合作对照、参照、后续回访）；上游场景筛选另列在 summary.json。')
 ex=cases(run,ids);(aud/'examples.json').write_text(json.dumps(ex,indent=1,ensure_ascii=False),encoding='utf8');lines+=['','## 两种做对和一种做错的现场记录','按事前定义的固定顺序各取首例，是关于“具体做了什么”的说明，不是额外证据或发生率。']
 for t in ['复试救回','另试挽回','自选走错']:
  if t not in ex:lines.append('- '+t+'：本批没有符合条件的案例。');continue
  e=ex[t];lines.append(f'- {t}：来源{e["source"]}/{e["track"]}、根{e["root"]}。首项{e["first"]["operation"]}实试效用差{e["first"]["observed"][1]:+d}；模型随后'+('复试同项' if e['repeat'] else '另试'+str(e['second']['operation']))+f'，第二次差{e["second"]["observed"][1]:+d}。最终留用'+(str(e['kept']) if e['kept'] else '原方案B')+f'。复试/换法两分支的真实8次回访增量分别{e["repeat_future"]:+.3f} / {e["switch_future"]:+.3f}。')
 lines+=['','本次实践指模型实际运行本地环境、读回反馈，而不是模型自己想象结果；不是对真实装置或通用RFL的验证。不同方案的对照回合不计为独立科学样本。研究者仍给定动作语言、首查询、效用定义与有限预算，模型学的是在其中预测和分配实践。']
 with dest.open('x',encoding='utf8') as f:f.write('\n'.join(lines)+'\n')
if __name__=='__main__':main()

