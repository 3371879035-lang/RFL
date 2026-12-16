from source426 import *
from math import log
from diagnose426 import language,rich
def comparison(rows,nm):
 if not rows:return dict(n=0)
 act=np.array([r['decision']['keep']['full'] for r in rows]);ref=np.array([r['decision']['keep'][nm] for r in rows]);h=np.array([r['halves'] for r in rows])/16;y=h.mean(1);d=act-ref;gg=d*y;src=np.array([r['i'] for r in rows]);ids=np.array([r['id'] for r in rows]);_,inv,c=np.unique(ids,return_inverse=True,return_counts=True)
 return dict(n=len(rows),keep=int(ref.sum()),utility=float((ref*y).mean()),full_minus=float(gg.mean()),equal_root_difference=float(np.average(gg,weights=1/c[inv])),changed=int((d!=0).sum()),add=int((d==1).sum()),drop=int((d==-1).sum()),better=int((gg>0).sum()),worse=int((gg<0).sum()),tied_change=int(((gg==0)&(d!=0)).sum()),halves=(d[:,None]*h).mean(0).tolist(),by_source={str(i):dict(n=int((src==i).sum()),delta=float(gg[src==i].mean())) for i in np.unique(src)})
def scores(rows):
 if not rows:return dict(n=0)
 eps=1e-15;dif=[];po=[];oh=np.eye(3);one=np.eye(9)
 for r in rows:
  c=r['forecast'];a=r['decision'];h=r['check_H'];e6,e7=r['obs'][1::2];j=e6*3+e7;L=np.asarray(c['L']).reshape(3,9);p=np.asarray(c['pr']);p0=p@L;p1=L[h];y=one[j];g=np.array(a['posterior']) if a['winner'] is not None else p;rp=np.array(a['posterior']);dif.append([-log(p0[j]),-log(p1[j]),sum((p0-y)**2),sum((p1-y)**2)]);po.append([-log(p[h]),-log(rp[h]),-log(g[h]),sum((p-oh[h])**2),sum((g-oh[h])**2),int(p.argmax()==h),int(g.argmax()==h)])
 a,b=np.mean(dif,axis=0),np.mean(po,axis=0)
 return dict(n=len(rows),joint_process_logloss=dict(pooled=float(a[0]),forecast_given_later_measured_pattern=float(a[1]),improvement=float(a[0]-a[1])),joint_process_brier=dict(pooled=float(a[2]),by_pattern=float(a[3])),pattern_logloss=dict(before_process=float(b[0]),after_all_unfiltered=float(b[1]),after_only_if_supported=float(b[2])),pattern_brier=dict(before=float(b[3]),after=float(b[4])),pattern_top1_accuracy=dict(before=float(b[5]),after=float(b[6])))
def runstats(rows):
 if not rows:return dict(n=0)
 zz=[r for r in rows if r['tie']];sp=[r for r in zz if r['forecast']['can']];ap=[r for r in zz if r['decision']['winner'] is not None];st=Counter(r['decision']['status'] for r in rows);truth=Counter(str(r['check_H']) for r in zz);matrix={str(i):dict(Counter(str(r['check_H']) for r in ap if r['decision']['winner']==i)) for i in (0,1)};ct=Counter();possible=0
 for r in zz:
  a=r['decision'];previous=a['keep']['masked'];possible+=int(np.any(np.array(r['forecast']['presealed_retain'])!=previous))
  if a['winner'] is None:assert a['full']==a['old'] and a['keep']['full']==a['keep']['masked']
  if a['winner'] is not None:ct['numeric_up']+=int(a['full']>a['old']);ct['numeric_down']+=int(a['full']<a['old']);ct['unchanged_value']+=int(a['full']==a['old']);ct['shadow_agrees']+=int(a['winner']==r['check_H']);ct['shadow_opposite']+=int(1-a['winner']==r['check_H']);ct['shadow_unresolved']+=int(r['check_H']==2)
 cal={}
 for h in (0,1,2):
  subset=[r for r in sp if r['check_H']==h];pred=[r['forecast']['mode_forecasts'][h] for r in subset];data=[v for r in subset for v in r['obs'][1::2]]
  if subset:cal[str(h)]=dict(roots=len(subset),avg_forecast=np.mean(pred,axis=0).tolist(),actual_pair_marginal=(np.bincount(data,minlength=3)/len(data)).tolist())
 return dict(n=len(rows),roots=len(set(r['id'] for r in rows)),double_ties=len(zz),pre_separable=len(sp),supported=len(ap),abstained=len(zz)-len(ap),status=st,what_supported_means=ct,mode_truth=truth,by_declared_vs_shadow_H=matrix,any_presealed_cell_could_flip=possible,forecast_all_ties=scores(zz),forecast_pre_separable=scores(sp),forecast_named_pre_separable=scores([r for r in sp if r['check_H']!=2]),process_rate_by_independently_checked_mode=cal,actions={nm:comparison(rows,nm) for nm in ('full','masked','ordinary','swapped')},step6=sum(r['step'][0] for r in rows),step7=sum(r['step'][1] for r in rows),step_shadow=sum(r['step_shadow'] for r in rows))
def write(o,rows):
 rows=sorted(rows,key=lambda r:(r['i'],r['w'],r['k'],r['u']));zz=[r for r in rows if r['tie'] and r['stratum']==1];examples={}
 categories=[('corrected_for_better',lambda r:(r['decision']['keep']['full']-r['decision']['keep']['masked'])*sum(r['halves'])>0),('corrected_for_worse',lambda r:(r['decision']['keep']['full']-r['decision']['keep']['masked'])*sum(r['halves'])<0),('supports_and_shadow_agrees',lambda r:r['decision']['winner']==r['check_H']),('supports_but_opposite',lambda r:r['decision']['winner'] is not None and r['decision']['winner']==1-r['check_H']),('supports_but_shadow_unknown',lambda r:r['decision']['winner'] is not None and r['check_H']==2),('distinct_but_undecided',lambda r:r['decision']['status']=='insufficient_evidence'),('no_pre_separation',lambda r:r['decision']['status']=='no_distinct_forecast')]
 for nm,func in categories:
  x=next((r for r in zz if func(r)),None)
  if x is not None:examples[nm]=x
 dump(P26/'examples.json',examples);sets={'primary_all':[r for r in rows if r['stratum']==1],'primary_tie':zz,'primary_nontie':[r for r in rows if r['stratum']==1 and not r['tie']],'secondary_all':[r for r in rows if r['stratum']==2],'secondary_tie':[r for r in rows if r['stratum']==2 and r['tie']]};out={nm:runstats(rr) for nm,rr in sets.items()};audit=read(o/'audit.json');out.update(complete=True,counts=audit['counts'],physical=audit['physical'],cost=audit['cost'],blind_seconds=read(o/'exit.json')['wall'],audit=sha(o/'audit.json'),examples=sha(P26/'examples.json'));dump(P26/'result.json',out);return out,examples
def render(v,ex):
 main=v['primary_tie'];allp=v['primary_all'];sec=v['secondary_tie'];settings=read(P26/'fit'/'model.json');summ=main['what_supported_means'];pr=main['forecast_pre_separable'];ctl=main['actions']
 T=['# V426｜两次结果都打平，事前写出的过程猜想经得起实试吗？','',f"公开热过程调度模拟器，8个来源各32窗，两条经历线。{v['counts']['ordinary']} 次普通任务，达到前段条件的 {v['counts']['screen']} 案次分别亲试前两项；随后事前入组 {allp['n']} 个争议及 {v['secondary_all']['n']} 个抽取的同意案次。争议中有 {main['n']} 个两次实际整套复试的终局差均为零（{main['roots']} 个不同根号），这是主要比较。另有 {sec['n']} 个同意案次打平，分开报告。每案锁定决定后另用4次独立扰动复验过程倾向，再用不同的32次配对扰动评估实际用处。",'',f"**先说，再试。** 每案事前记录 H1/H2/H?、两说对另一个公开通道的不同概率、未观测的概率、第一次读数给定时的第二次预测，及每种反馈后可能留/不留的决定。H是四次中至少三次呈某种可见倾向的操作定义，不是隐藏的物理因果标签。新模型用了既有独立练习，不重新跑旧盲测；在 {settings['calibration_rows']} 个练习案次校准，另 {settings['check_rows']} 个整批留出不回调，学得证据温度τ={settings['tau']:.2f}，该过程证据进入效用修正的比例β={settings['beta']:.4f}。",'',f"双平 {main['n']} 案里，{main['pre_separable']} 案事前两说对同一可见过程给出相反多数预测且有历史支持；最后 {main['supported']} 案足以暂时偏向一种猜想，{main['abstained']} 案保留未定。实际支持的猜想在独立4次复验中，同向 {summ.get('shadow_agrees',0)}、反向 {summ.get('shadow_opposite',0)}、复验仍不确定 {summ.get('shadow_unresolved',0)}。所有未定案次最终预测及决定与遮过程对照一致。"]
 if pr['n']:
  a=pr['joint_process_logloss'];b=pr['pattern_logloss'];T+=['',f"在事前能区分的 {pr['n']} 案中，用后四次独立测出的类型检验**事前**的两次过程联合预报，对数损失 {a['forecast_given_later_measured_pattern']:.4f}，不分类型给统一预报为 {a['pooled']:.4f}（小为好，不是决策者预知类型）。反过来预测那四次会呈哪种倾向，未看过程时 {b['before_process']:.4f}，按实际证据门槛接纳后 {b['after_only_if_supported']:.4f}。"]
 T+=['','|同样两次实际复试的策略|留目标数|相对原行动平均效用|过程法减此对照|过程法较好 / 较差 / 改判但平|','|---|---:|---:|---:|---:|']
 for nm,label in [('full','先写预期，再按实际过程更新'),('masked','同样亲试，只遮新过程；沿用V425直接更新'),('ordinary','普通补练：本案全部实测差累计'),('swapped','诊断：对调两说的过程似然')]:
  a=ctl[nm];T.append(f"|{label}|{a['keep']}|{a['utility']:+.6f}|{a['full_minus']:+.6f}|{a['better']} / {a['worse']} / {a['tied_change']}|")
 a=ctl['masked'];b=ctl['ordinary'];T+=['',f"主组同预算：两次整套实试分别花 {main['step6']}、{main['step7']} 环境步，每组相同（历史建模的离线成本不相同）。预封的所有过程分支中，{main['any_presealed_cell_could_flip']} 案至少有一种分支足以改实际留用；真正发生的改判 {a['changed']} 次，留原改为留目标 {a['add']}，留目标改为留原 {a['drop']}。相对遮过程的两半差 {a['halves'][0]:+.6f}/{a['halves'][1]:+.6f}；相对普通补练 {b['halves'][0]:+.6f}/{b['halves'][1]:+.6f}。不把回合数当独立科学样本。"]
 if sec['n']:
  a=sec['actions']['masked'];b=sec['actions']['ordinary'];T+=['',f"**单列同意案次**：双平 {sec['n']}，事前可区分 {sec['pre_separable']}，过程支持 {sec['supported']}。过程法相对遮过程改变 {a['changed']} 次，差 {a['full_minus']:+.6f}；相对普通补练差 {b['full_minus']:+.6f}。不与主组合并。"]
 labels={'corrected_for_better':'实际纠正留用','corrected_for_worse':'实际改错留用','supports_and_shadow_agrees':'预言得到复验支持','supports_but_opposite':'复验与推断相反','supports_but_shadow_unknown':'复验仍未定','distinct_but_undecided':'事前不同、事后仍分不出','no_pre_separation':'两种预言本身分不开'}
 T+=['','## 实际案例（各类按固定顺序首例；类别可能落到同一案）']
 for nm,r in ex.items():
  c=r['forecast'];w=c['wording'];Hc=r['check_H'];Hn=['H1','H2','未定'];es=[w['outcomes'][x] for x in r['obs'][1::2]];a=r['decision'];h1,h2=c['yes_if_observed'][:2];b,e=r['obs'][1::2];cond=np.array(c['next_given_first_and_two_ties']);po='未定' if a['winner'] is None else Hn[a['winner']]
  T+=['',f"**{labels[nm]}**（来源{r['i']} / 窗{r['w']} / {r['k']} / {r['u']}）。H1：{w['H1']}；H2：{w['H2']}。事前指定：{w['test']} 若双平且可见，两说预期“是”的概率分别为 {h1:.1%} 与 {h2:.1%}。实见“{es[0]}、{es[1]}”；给定第一张读数，事前条件表中对第二次实际结果的概率分别 {cond[0,b,e]:.1%}、{cond[1,b,e]:.1%}。裁决 {po}；四次独立复验计数（达到/未达到/不可见）{r['shadow_counts']}，类型{Hn[Hc]}。遮过程预测 {a['old']:+.5f} → 读过程 {a['full']:+.5f}；后32次目标相对原行动的差 {sum(r['halves'])/32:+.5f}。"]
 T+=['','这是已有强化反馈机制的一个受限环节：能否在相同终局下分辨可复验的过程倾向，和能否据此改善最终选择，是两个不同问题。不能把单一案例或局部均值外推成总体优势、真实原因或通用学习能力。','', '[事前方案](PROTOCOL.md) · [数学定义](MODEL.md) · [完整数据](result.json) · [训练与独立整批留出](fit/model.json) · [逐案预报和实试示例](examples.json) · [从原始轨迹复核](blind1/audit.json)'];(P26/'RESULT.md').write_text('\n'.join(T)+'\n',encoding='utf8')
if __name__=='__main__':
 o=P26/'blind1';d=read(o/'audit.json');S=[]
 for a in d['workers']:
  f=o/f"verified_{a['i']}.json.gz";assert sha(f)==a['sha']
  with gzip.open(f,'rt',encoding='utf8') as z:S.extend(json.load(z))
 v,e=write(o,S);render(v,e);settings=read(P26/'fit'/'model.json');explain={str(s):rich([r for r in S if r['stratum']==s],settings['beta']) for s in (1,2)};dump(P26/'belief_changes.json',explain);a=explain['1']['supported_relative_to_prior_mode'];file=P26/'RESULT.md';notes=language(file.read_text(encoding='utf8'));notes+='\n\n在主组获支持的猜想中，强化原先最可能的类型 '+str(a.get('reinforced',0))+' 次，从原未定类型改为明确类型 '+str(a.get('from_undetermined',0))+' 次，两个已命名猜想间真正翻转 '+str(a.get('reversed_between_named',0))+' 次。不能把这些都叫“推翻旧判断”。[判断方向与事后诊断](belief_changes.json)；[通道名称的原始定义](../contrastive_hypothesis_v286/arena.py)。\n';file.write_text(notes,encoding='utf8');print(v['counts'],flush=True)
