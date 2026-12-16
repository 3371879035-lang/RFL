"""Matched, per-initial-failure counts. The 48 rotated readings are folded inside a root."""
from infra411 import P,read,dump,np,Counter,sha
from collections import defaultdict
import sys
NAMES=dict(full='反馈后选复试或新案',advance='同一模型，第二试前定第三步',plain='直接学实试后效（无新增解释特征）',mask_second='直接头不看第二回执',repeat='固定复试第二步的改法',old_cross='旧跨方案推断后固定复试',direct3='三次直接复试同一先验首选',simple_switch='实试不正即换至旧跨项首选',yoked='同样时机探索，真新项中随机选',analytic='只据历史估算试验价值',information='只选最能区分历史的试法',history_fit='只在历史档案训练',half_fit='档案加半程实练',legacy408='V408b原四项对照')
def sm(rr,key):
 z=Counter()
 for r in rr:z.update(r[key])
 return z
def groups(rr,key):
 out=defaultdict(Counter)
 for r in rr:
  for n,c in r[key].items():out[n].update(c)
 return out
def direction(x,eps=1e-12):return [sum(v>eps for v in x),sum(v < -eps for v in x),sum(abs(v)<=eps for v in x)]
def spread(out):
 groups=defaultdict(Counter);newex={};exam=defaultdict(lambda:[0,0,0]);events=Counter()
 for src in sorted((out/'capture').iterdir()):
  for dp in sorted(src.glob('*_blind')):
   for k in 'UT':
    for r in read(dp/(k+'_cases.json')):
     if 'q' not in r:continue
     y=np.array([[tr['y'][str(j)][1] for j in range(6)] for tr in r['future']]);v=y.mean(0);s=r['s']['full'];b=r['b']['full'];q=r['q']['full'];c=r['c'];a=r['keep']['full'];z=v[a] if a>=0 else 0.
     missed=v.max()>0 and max(v[c],v[s])<=0;pos=max(v[s],v[b])>0
     o1u=r['second_test']['y'][str(s)][1];subsets=['all','second_negative' if o1u<0 else 'second_positive' if o1u>0 else 'second_neutral']+(['opportunity'] if v.max()>0 else ['no_positive'])+(['old_missed'] if missed else [])+(['outside'] if b not in (q,s,c) else [])+(['feedback_redirected'] if b!=r['advance'] else [])
     for n in subsets:
      g=groups[n];g.update(n=1,q_pos=int(v[q]>0),after_2_seen=int(max(v[q],v[s])>0),after_3_seen=int(max(v[q],v[s],v[b])>0),eligible_offered_pos=int(pos),kept_good=int(z>0),new_untested=int(b not in (q,s)),new_outside=int(b not in (q,s,c)),no_nom=int(not pos),found_not_kept=int(pos and z<=0),found_chose_base=int(pos and a<0),found_chose_nonpos=int(pos and a>=0 and z<=0),b_positive=int(v[b]>0),b_nonpos_third_but_positive=int(v[b]>0 and r['third']['y'][str(b)][1]<=0),full_u=z,third_changed=int(b!=s),changed_vs_advance=int(b!=r['advance']),vs_advance=z-(v[r['keep']['advance']] if r['keep']['advance']>=0 else 0.),vs_yoked=z-(v[r['keep']['yoked']] if r['keep']['yoked']>=0 else 0.),vs_repeat=z-(v[r['keep']['repeat']] if r['keep']['repeat']>=0 else 0.))
     if b!=s:
      lbl=(y[:,b]>y[:,s]).astype(int);events.update(challenges=1,event_wins=int(lbl.sum()),binary_observations=len(lbl))
      fc=r['forecast'];p=fc['p_b_beats_s'];v1=r['post'][1];two=all(group is not None for group in fc['groups'])
      for tag in ('all', 'two' if two else 'only_one'):
       e=exam[tag];e[0]+=1;e[1]+=float(np.mean((p-lbl)**2));e[2]+=float(np.mean((v1-lbl)**2))
     if missed and z>0 and b not in (q,s,c) and 'genuine' not in newex:newex['genuine']=dict(root=r['rt'],source=int(src.name),track=k,q=q,s=s,c=c,b=b,change=r['opts'][b],second=r['second_test']['y'][str(s)],third=r['third']['y'][str(b)],keep=a,held=round(float(z),3))
 return dict(groups=groups,forecast=exam,events=events,example=newex)
def main():
 mode,sess,trn=sys.argv[1:4];out=P/sess;train=P/trn;lr=read(out/'audited_live.json')['sources'];rot=read(out/'rotated.json')['sources'];native=read(out/'exit.json');te=read(train/'exit.json')
 H=read(P/read(train/'start.json')['history']/'exit.json');H['weight']=sum(worker['weight'] for worker in H['workers']);H['views']=sum(worker['views'] for worker in H['workers']);pack=read(out/'package_checked.json')
 M=groups(lr,'metrics');pairs=groups(lr,'pairs');R=groups(rot,'metrics');rpairs=groups(rot,'pairs');N=sm(lr,'roots');Z=sm(lr,'mech');F=sm(rot,'mech');C=sm(lr,'cost');info=spread(out);n=N['eligible'];D={};met=[]
 for role,t in NAMES.items():
  x=M[role];y=R[role];p=pairs.get(role,Counter(dict(d=0)));rp=rpairs[role]
  a=[v['pairs'].get(role,{}).get('d',0) for v in lr];ar=[r['pairs'][role]['d'] for r in rot]
  row=dict(role=role,label=t,live_utility=x['u']/n,rot_utility=y['u']/n,goal=x['goal']/n,steps_per_failure=x['steps']/n,good=x['good'],harm=x['harm'],miss_found=x['miss_found'],miss_kept=x['miss_kept'],miss_outside_found=x['miss_new_found'],miss_revisited_q=x['miss_revisit_found'],rot_miss_found=y['miss_found'],rot_miss_kept=y['miss_kept'],full_minus=p['d']/n,rot_full_minus=rp['d']/n,paired_live_source_wlt=direction(a),rot_source_wlt=direction(ar),delta_good_won=p['new_good'],delta_good_lost=p['lost_good'],paired_root_wlt=[p['win'],p['lose'],p['tie']] if role!='full' else [0,0,n])
  met.append(row);D[role]=row
 alls=info['groups']['all'];op=info['groups']['opportunity'];mm=info['groups']['old_missed'];assert M['full']['miss_found']==mm['eligible_offered_pos'] and M['full']['miss_kept']==mm['kept_good'] and sm(lr,'roots')['eligible']==sum(x['mech']['n'] for x in rot)
 co=sm(te['workers'],'counts');tc=sm(te['workers'],'cost');te_seconds=[v['seconds'] for v in te['workers']];te_waves=[v['waves'] for v in te['workers']]
 audit=read(train/'audited.json');assert len(audit['sources'])==len(lr) and audit['freeze']==te['frozen']
 data=dict(note='Per eligible initial failure. Intervention is a whole conditional edit. Held mean over eight actual new disturbances (not an oracle).',mode=mode,train=dict(archive_roots=H['weight'],archive_views=H['views'],fresh=co,cost=tc,wall=te['wall'],source_waves=te_waves,source_seconds=te_seconds,freeze=te['frozen']),blind=dict(ordinary=N,physical=C,workers=native['workers'],mech=Z,rot_miss_root_equiv=F['miss_equiv'],details=info),results=met,paired_live=pairs,paired_rotation=rpairs,package=pack,examples={tag:next((v['examples'][tag] for v in lr if tag in v['examples']),None) for tag in ('saved_outside_old','improve','hurt','second_help','second_hurt')},per_source=[dict(i=r['i'],n=r['mech']['n'],miss=r['mech']['missed'],full_u=r['metrics']['full']['u']/r['mech']['n'],vs_repeat=r['pairs']['repeat']['d']/r['mech']['n'],vs_yoked=r['pairs']['yoked']['d']/r['mech']['n'],vs_plain=r['pairs']['plain']['d']/r['mech']['n'],vs_advance=r['pairs']['advance']['d']/r['mech']['n']) for r in lr])
 if mode=='formal':data['teaching_signal']=read(train/'teaching_signal.json')['counts']
 dump(out/'summary.json',data)
 text=['# V411｜最后一次是继续复试，还是提出不同的改法？','',
 f"在 {N['ordinary']:,} 次全新普通首局中，{N['fail']:,} 次失败、{n:,} 次取得六项完整候选；成功首局没有附加诊断。试验相对原程序的净效用计为0表示没有净改变，不是任务分数为零。下表的有益/有害与漏项均按锁定决定后8个实跑新扰动的平均净效用定义。结果仅限本热过程任务、既定六项语言和预算。",'',
 f"先由历史档案 {H['weight']:,.0f} 个原根形成 {H['views']:,} 个视角（总权仍是原根数），再在 {co['ordinary']:,} 个普通首局中取得 {co['eligible']:,} 个新的训练失败；{co['choices_differ']:,} 个根里第三试的不同选择产生了不同的后续教学目标。每来源 {min(te_seconds)/60:.1f}–{max(te_seconds)/60:.1f} 分钟，完成 {min(te_waves)}–{max(te_waves)} 波；训练8源并发墙钟 {te['wall']/60:.1f} 分钟。保留失败/零值；是学下一次怎么实试的小型权重头，没重训普通热过程控制器。",'',
 '## 固定模型在新任务上的逐例对照','',
 '|三试方案|8扰动净效用/失败|轮换净效用/失败|回访达标率|有益 / 有害留用|在旧法同时漏掉的根上：试到 / 留下正项|逻辑步/失败|','|---|---:|---:|---:|---:|---:|---:|']
 for x in met:
  text.append(f"|{x['label']}|{x['live_utility']:+.6f}|{x['rot_utility']:+.6f}|{x['goal']:.2%}|{x['good']} / {x['harm']}|{x['miss_found']} / {x['miss_kept']}|{x['steps_per_failure']:.2f}|")
 text+=['','每方法每个可调查失败同为3轮成对试验，每轮原程序／被试整案／共同参照共3次模拟；各方法只接收自己问到的结果。物理采集按相同整案/扰动共用轨迹。额外全分支的教师试训与新扰动的裁判回访另外记账、并非线上免费让模型偷看。逻辑模拟步数如表，等试验数不假称等CPU时间。','',
 '## 谁本来没被试到，谁看见后没留下','',
 f"- 六项中至少一项回访为正：{Z['opportunity']} / {n}。两条原先的提名都非正、有其他可行候选：{Z['missed']}。新方法在这批根中实际试到 {mm['eligible_offered_pos']}、留下 {mm['kept_good']}；其中不属原两提名及首探、真正不同的项试到 {M['full']['miss_new_found']}，留下 {M['full']['miss_new_kept']}。重新去试首探就问过的项贡献 {M['full']['miss_revisit_found']} 次命中（不是发现从未试过的项）。",
 f"- 在所有 {Z['opportunity']} 个有正项的根里：{op['no_nom']} 个在最后两次能留下的选项中没有任何正项；{op['found_not_kept']} 个有正项却没留下（其中 {op['found_chose_base']} 个留原案，{op['found_chose_nonpos']} 个留另一个非正改法），另 {op['kept_good']} 个留下正项。正项按8回访定义，不是模型事前知道的最优答案。",
 f"- 所有可调查失败中，完整模型前两次曾经亲试过正项 {alls['after_2_seen']}，第三次之后为 {alls['after_3_seen']}。不要把“碰到过”写成“已留用”。",
 f"- 完整模型 {Z['challenged']} 次挑战第二试的方案，其中 {Z['two_groups']} 次有两组方向不同的历史，{Z['different_mode']} 次两组预测最可能出现的回执类别也不同。第三条实回执后，对未来挑战者是否优于第二试方案的逐回访二元预测，Brier 从 {Z['brier_before']/max(1,Z['challenged']):.6f} 到 {Z['brier_after']/max(1,Z['challenged']):.6f}（低更好，同一事件和样本）；这不是原因占比。",
 '', '## 同根配对：完整模型减去对照','',
 '|对照|现场均差|根 胜/负/平|8来源 胜/负/平|48轮换均差|轮换来源 胜/负/平|新增/失去有益留用数|','|---|---:|---:|---:|---:|---:|---:|']
 for x in met[1:]:
  join=lambda a:'/'.join(map(str,a))
  text.append(f"|{x['label']}|{x['full_minus']:+.6f}|{join(x['paired_root_wlt'])}|{join(x['paired_live_source_wlt'])}|{x['rot_full_minus']:+.6f}|{join(x['rot_source_wlt'])}|{x['delta_good_won']} / {x['delta_good_lost']}|")
 text+=['',f"同一个头在看第二条回执前／后作出的第三步选择有 {Z['decision_changed_by_receipt']} 次不同。轮换是8个已经实跑的扰动循环作为首二试，每对轮取另外6个中的1个作第三试、余5个计分；每个原根内平均48种读法，不能把样本量乘以48。固定来源和有限回访均不作总体显著性或因果解释宣称。",'','## 两条具体的实试轨迹','']
 for label,cn in [('second_help','读第二回执后有利于最终留用'),('second_hurt','读第二回执后反而不利'),('saved_outside_old','找到并留下旧提名以外的正项')]:
  x=data['examples'][label]
  if x is None:continue
  text.append(f"- {cn}（{x['i']}/{x['track']}，根 {x['root']}）：首探 {x['opts'][x['q']]} 得 {x['first']}，继而试 {x['opts'][x['s']]} 得 {x['second']}；事前承诺第三试看 {x['opts'][x['ahead']]}，看见第二试后完整模型实际第三试 {x['opts'][x['b']]} 得 {x['third']}。留用索引 {x['locked']}（−1=原案）；未来8扰动净效用：完整 {x['our_u']:+.3f}、承诺 {x['advance_u']:+.3f}、固定复试 {x['repeat_u']:+.3f}。")
 text+=['','## 第二条亲试反馈如何影响第三步（描述，不据此选模型）','','|第二试相对原程序效用|案例|另试而非复试|与事前承诺不同|净效用差/失败（对事前承诺）|','|---|---:|---:|---:|---:|'];
 for sub,lab in [('second_negative','负'),('second_neutral','零'),('second_positive','正')]:
  gg=info['groups'][sub];text.append('|{}|{}|{}|{}|{:+.6f}|'.format(lab,gg['n'],gg['third_changed'],gg['changed_vs_advance'],gg['vs_advance']/max(1,gg['n'])))
 text+=['','## 边界、账目、交付','',
 f"- 新练习物理记录 {tc['episodes']:,} 次模拟、{tc['steps']:,} 步；新盲考（含普通首局、各对照和回访）{C['episodes']:,} 次、{C['steps']:,} 步。上游选场/预筛另见两份exit.json；不能以这些过程步数为独立N。",
 f"- 冻结权重SHA256：{te['frozen']}。独立从原始轨迹核对了练习、所有盲考留用与回访；独立包离开研究导入路径后，在按顺序每来源每线前4个可用根的 {pack['counts']['sessions']} 个角色会话核对 {pack['counts']['decisions']} 个决定。",
 '- 接线时第二次微型捕获 blind_wire2 的模拟根波号与面板波号不一致，环境查不到根而中止；保留异常、未计入实验。改为传同一波号，在新微型根 blind_wire3 对好顺序后才用统一入口启动正式捕获；未就盲考结果改训练/挑模型。旧实验不动。',
 '- 这次既未用生成语言的新假说、也未让网络创造第七个方案；研究的是在六个条件干预里用历史形成可对比的预期、靠自己获得的回执决定再试哪一个，并按整案实际后果决定留用。不能把这一层写成发现根本原因或通用学习已经完成。']
 if mode=='formal':
  k=data['teaching_signal'];text+=['','## 实练为何常常没有不同的教学信号（冻结后诊断）','',f"在 {k['flat']} 个给六种第三试打出相同后效的练习根中，{k['all_mean_zero']} 个的六项改法在四个另外实跑扰动上相对原案均值都为零；另有 {k['unequal_followup_payoffs']} 个的后效本来有区别。其中 {k['same_retention_each_branch']} 个是在两次试验扰动中，每次换试哪一项都不会改变最终留下的方案。还有 {k['different_retention_tied_per_branch']} 个确实留了不同的整案，但它们在本次回访的实际后效相同。这描述的是本次采样和已规定的采纳办法，不是证明这些失败永远不可改善。详见 practice1/teaching_signal.json。"]
 dest=(P/'RESULTS.md' if mode=='formal' else out/'RESULTS_wire.md')
 with dest.open('x',encoding='utf8') as f:f.write('\n'.join(text)+'\n')
 print(jsonish([[x['role'],x['live_utility'],x['miss_found'],x['miss_kept']] for x in met]))
def jsonish(x):
 import json
 return json.dumps(x,ensure_ascii=False)
if __name__=='__main__':main()


