from infra412 import *
from memory412 import ALL
from collections import defaultdict
NAMES=dict(full='模型跨局复查',v411='原V411，每票留在当前任务',random='同时间、同票数，随机选待复查经验',pre='同一模型，分配返查票时不读新情境的实试',recipient_only='同样在新情境亲试，但不回原案',unlinked='同菜单，只看两边各自经验',similar='最相似的经验，新情境实试为正才回原案',archive_only='同构模型，仅用历史教学（仅重排）')
def total(rows,k):
 c=Counter()
 for r in rows:c.update(r[k])
 return c
def grp(rows,k):
 c=defaultdict(Counter)
 for r in rows:
  for tag,m in r[k].items():c[tag].update(m)
 return c
def directions(values):return [sum(v>1e-12 for v in values),sum(v< -1e-12 for v in values),sum(abs(v)<=1e-12 for v in values)]
def inspect(out):
 totals=defaultdict(Counter);shared=Counter();by=defaultdict(Counter);pooldetails=Counter()
 for ds in sorted((out/'capture').iterdir()):
  for dp in sorted(ds.glob('*_blind')):
   for k in 'UT':
    rec=[r for r in read(dp/(k+'_cases.json')) if 'q' in r];ref={r['rt']:r for r in rec}
    means={r['rt']:np.asarray([[a['y'][str(j)][1] for j in range(6)] for a in r['future']]).mean(0) for r in rec}
    for h,r in enumerate(rec):
     if r['kind']!='receiver':continue
     c=rec[h+1] if h+1<len(rec) and rec[h+1]['kind']=='payer' else None;ls=r['plan']['links'];pools={a[0] for a in ls if means[a[0]][a[1]]>0};shared.update(respondents=1,any_beneficial_original=int(bool(pools)),beneficial_original_cases_on_offer=len(pools),complete_with_beneficial_original=int(bool(c) and bool(pools)),complete_beneficial_original_cases_on_offer=len(pools) if c else 0)
     if len(ls)>1:pooldetails['multiple_links']+=1
     for n in ALL:
      idx=r['plan']['choice'][n]
      if idx<0:continue
      rt,j,d=ls[idx];Y=means[rt][j];m=totals[n];returned=bool(c and c['plan']['return_to'][n] is not None);obs=r['third']['y'][str(d)];term=obs[1]
      m.update(linked=1,selected_old_good=int(Y>0),selected_old_harm=int(Y<0),selected_old_flat=int(Y==0),selected_old_good_complete=int(bool(c) and Y>0),linked_benefits_new=int(means[r['rt']][d]>0))
      if n=='full':by[str(np.sign(term))].update(n=1,complete=int(bool(c)),selected_old_good=int(Y>0),returned=int(returned),accepted=int(returned and ref[rt]['final'][n]==j),rescued=int(returned and ref[rt]['final'][n]==j and Y>0),harmed=int(returned and ref[rt]['final'][n]==j and Y<0))
      if n=='full' and c:
       whereold=ref[rt]['final'];wherec=c['final'];oldpay=lambda a:0 if a<0 else means[rt][a];cpay=lambda a:0 if a<0 else means[c['rt']][a];delta=oldpay(whereold['full'])-oldpay(whereold['pre'])+cpay(wherec['full'])-cpay(wherec['pre'])
       if bool(c['plan']['return_to']['full'])!=bool(c['plan']['return_to']['pre']):shared.update(redirected=1,redirected_net=delta,redirected_win=int(delta>0),redirected_loss=int(delta<0),redirected_tie=int(delta==0))
 return dict(funnel=shared,by_role=totals,by_receiver_receipt=by)
def main():
 mode,exam,fitname,pr=sys.argv[1:5];o=P/exam;fit=P/fitname;pr=P/pr;prraw=read(pr/'exit.json');hist=P/('wire_archive1' if mode=='wire' else 'archive1')
 a=read(o/'audited.json')['source'];rot=read(o/'rotated.json')['sources'];pk=read(o/'package_audit.json');pa=read(pr/'audited.json')['source'];f=total(a,'flow');cases=total(a,'counts');phys=total(a,'cost');rs=grp(rot,'arms');rd=grp(rot,'paired');M=grp(a,'arm');pair=grp(a,'pair');cal=total(a,'cal');details=inspect(o);n=cases['eligible'];te=total(prraw['workers'],'n');pc=total(prraw['workers'],'cost');ac=total(read(hist/'exit.json')['workers'],'counts');fr=total(read(fit/'exit.json')['workers'],'counts')
 assert len(pa)==len(a) and fr['failures']==te['usable'] and f['return_changed_by_receipt']==details['funnel']['redirected'] and pk['zip']==sha(P/('feedback_wire412.zip' if mode=='wire' else 'feedback412.zip'))
 base=M['v411']['u'];table=[]
 for key in ALL:
  m=M[key];p=pair[key];t=dict(role=key,name=NAMES[key],mean=m['u']/n,delta=(m['u']-base)/n,goal=m['goal']/n,rotated=rs[key]['u']/n,good=m['good'],harm=m['harm'],links=m['links'],offered_different=m['changed_B'],returned=m['returned'],tried_good=m['beneficial_return_target'],rescued=m['rescued'],wrongly_saved=m['wrongly_saved'],zero_value_save=m['neutral_saved'],tickets=m['tickets'],steps=m['steps']/n,original_delta_total=m['delta_anchor'],recipient_delta_total=m['delta_receiver'],payer_delta_total=m['delta_payer'],full_minus=p['d']/n if key!='full' else 0.,full_pairs=[p['w'],p['l'],p['t']] if key!='full' else [0,0,n],full_source_directions=directions([v['pair'].get(key,{}).get('d',0.) for v in a]),rot_full_minus=rd[key]['d']/n,rot_full_sources=directions([s['paired'][key]['d'] for s in rot]));table.append(t)
 ex={tag:next((z['examples'][tag] for z in a if tag in z['examples']),None) for tag in ('saved','wrong','positive_not_saved','ordinary')}
 data=dict(mode=mode,problem='Independent pending program rechecks within a common stream budget',scope='Eight existing thermal process sources; benchmark, not independent general-population confirmation.',train=dict(archive=ac,fresh=fr,ordinary_new=te['ordinary'],practice_cost=pc,practice_wall=prraw['wall'],per_source_seconds=[v['seconds'] for v in prraw['workers']],per_source_waves=[v['waves'] for v in prraw['workers']],fit_wall=read(fit/'exit.json')['wall'],new_teacher=total(pa,'teacher'),freeze=sha(fit/'freeze.npz')),blind=dict(counts=cases,flow=f,actual_native=phys,wall=read(o/'exit.json')['wall'],forecast_on_paid_checks=cal),table=table,details=details,arms=M,paired=pair,rotated=rs,rot_paired=rd,rot_source_dose=directions([z['paired']['archive_only']['d'] for z in rot]),examples=ex,package=pk,source_rows=[dict(i=r['i'],eligible=r['counts']['eligible'],loans=r['arm']['full'].get('returned',0),rescued=r['arm']['full'].get('rescued',0),harmed=r['arm']['full'].get('wrongly_saved',0),full_minus_old=r['pair']['v411']['d']/r['counts']['eligible'],full_minus_random=r['pair']['random']['d']/r['counts']['eligible'],full_minus_pre=r['pair']['pre']['d']/r['counts']['eligible']) for r in a])
 dump(o/'summary.json',data);G=details['funnel'];m=M['full'];rr=details['by_role']['full'];mixed=lambda a:'/'.join(map(str,a))
 t=['# V412｜尚未证实的改法能不能在后来的情境中学好？','',f"8个来源的两条热过程任务线。新练习 {te['ordinary']:,} 个普通首局、{te['usable']:,} 个可调查失败，每来源约 {min(data['train']['per_source_seconds'])/60:.1f}–{max(data['train']['per_source_seconds'])/60:.1f} 分钟，墙钟 {prraw['wall']/60:.1f} 分钟。另用此前 {ac['failures']:,} 个真实练习失败，不用V411盲考标签。实际亲试后果作学习目标，新权重拟合后冻结；不重训底层控制器。",'',f"全新盲考 {cases['ordinary']:,} 个首局，{n:,} 个可调查失败；成功不触发调查。每个可调查失败统一贡献3票，全臂每组实际 {m['tickets']:,} 票，每票由原程序、被试改法、同扰动参照三次模拟构成。可以把一张第三票转给过去的失败，不能凭另一局的结果直接改旧程序。所有留用都要先锁定，再在八个实跑新扰动单独计分。净效用是相对原程序的差，不是目标成功率。",'','|同预算方案|平均净效用/失败|相对原V411|轮换均值|有益/有害留用|旧案复查数|旧案救回/误留|全流每失败逻辑步|','|---|---:|---:|---:|---:|---:|---:|---:|']
 for v in table:t.append(f"|{v['name']}|{v['mean']:+.6f}|{v['delta']:+.6f}|{v['rotated']:+.6f}|{v['good']} / {v['harm']}|{v['returned']}|{v['rescued']} / {v['wrongly_saved']}|{v['steps']:.2f}|")
 t+=['','## 机会在哪里、损失在哪里','',f"- 四个旧案例各自产生的未决记录，用在一个以后到达的同源新失败；另一个以后到达的失败可支付回原案检验的代价。共 {f['anchors']} 个起始旧案、{f['unresolved_cases']} 个留下待查记录（共{f['unresolved_entries']}条）。{f['receivers']} 个接收方中 {f['receivers_ready']} 有可运行的类比，{f['multiple']} 有多条候选；{f['complete_groups']} 组有真实让票方。各组独立，未完成的尾组未被当作完整证据或从总成本删除。",
 f"- 完整策略在新情境复查 {m['links']} 次，{m['changed_B']} 次真的改变第三试的候选（其余试的是原策略也会试的操作，但与旧案有联系）。原时刻/原请求/替代请求完全相同 {m['exact_transfer']} 次，其余是保留请求对但时刻不同的类比。没有新增第七种操作。",
 f"- 在完整组里，有 {G['complete_beneficial_original_cases_on_offer']} 个后续八次均值为正的旧案出现在复查菜单（按旧根去重，每个旧根只属于一组）。完整模型在其中选中了 {rr['selected_old_good_complete']} 个，真的回原案复查其中 {m['beneficial_return_target']} 个，最后救回 {m['rescued']} 个。总原案复查 {m['returned']} 次，亲试为正并采纳 {m['return_positive']} 次；误留有害 {m['wrongly_saved']}，获准但八次回访均值为零 {m['neutral_saved']}。不是把复查次数当进步次数。",
 f"- 完整模型相对原法的总净效用逐地点分解：原案 {m['delta_anchor']:+.3f}、接收方 {m['delta_receiver']:+.3f}、让票方 {m['delta_payer']:+.3f}，除以全部 {n} 个可调查失败才是表里的每失败净差。原案学好与整条流赚不赚是两件事。",
 f"- 完整模型与事先不读接收实试的同模型在第六例有 {f['return_changed_by_receipt']} 次分配不同；在这些成组的原案+让票方结果上完整模型 {G['redirected_win']} 好、{G['redirected_loss']} 差、{G['redirected_tie']} 同。完整策略已支付复查的选择性样本 {cal['n']} 次上，预测原任务本次复查会否为正的 Brier（低更好） {cal['pre_brier']/max(1,cal['n']):.6f} → {cal['post_brier']/max(1,cal['n']):.6f}；不是所有待查案例上的概率校准，更不是失败原因占比。",
 '','## 原次序同根配对：完整方案减去对照','', '|对照|实际均差|实际胜/负/平|8来源方向|重排均差|重排来源方向|','|---|---:|---:|---:|---:|---:|']
 for v in table:
  if v['role']=='full':continue
  t.append(f"|{v['name']}|{v['full_minus']:+.6f}|{mixed(v['full_pairs'])}|{mixed(v['full_source_directions'])}|{v['rot_full_minus']:+.6f}|{mixed(v['rot_full_sources'])}|")
 t+=['',f"练习量仅在预先说明的真实轨迹重排上比较：仅旧档案 {rs['archive_only']['u']/n:+.6f}、档案+新增实练 {rs['full']['u']/n:+.6f}，差 {rd['archive_only']['d']/n:+.6f}，8来源正/负/平 {mixed(data['rot_source_dose'])}。两种重排各将八个真实扰动一半给三次实试+一次返查、剩余四个给裁判，然后交换；平均在原根内完成。没有新增独立样本，也不冒充单次在线主试验。",'','## 真实案例：给出的票来自哪里','']
 for tag,lab in [('saved','救回旧案'),('wrong','误留有害旧案'),('positive_not_saved','旧候选回访为正但本次未救回')]:
  x=ex[tag]
  if x is None:t.append(f"- {lab}：完整模型在本批未观察到。");continue
  t.append(f"- {lab}：来源 {x['i']}/{x['k']}，旧案 {x['orig']} 的 {x['old_opt']}；新案 {x['B']} 真试 {x['new_opt']} 得到 {x['third']}；任务 {x['payer']} 转出第三票，在原案实际复查得到 {x['old_retry']}。原改法八次净效用均值 {x['old_held']:+.3f}，接收方与让票方相对原法分别 {x['receiver_delta']:+.3f}/{x['payer_delta']:+.3f}。")
 t+=['','## 核对与范围','',f"物理记录：新练习 {pc['episodes']:,} 次模拟、{pc['steps']:,} 步；盲考 {phys['episodes']:,} 次模拟、{phys['steps']:,} 步（各臂相同任务/扰动共用真实运行，包含裁判回访；上游选场另外记账）。从原始轨迹核对了实际发票、同一旧案整案复查、取舍及回访；独立解压模型在首两波的 {pk['counts']['sampled_roots']} 个根、{pk['counts']['sessions']} 个会话重现 {pk['counts']['decisions']} 个决定，其中真实指向旧任务的票 {pk['counts'].get('real_origin_tickets',0)} 张。",'',
 '这是一种有限的、四条旧案例可供调取的跨局复查机制，未实现自由选择任意旧经历或生成全新操作；同请求对的迁移是候选语言约束，不是因果证明。等时机随机组共享完整臂的分配时机、自己随机选经验并只用自己的实试结果留案，不能写成独立自主的随机调度器。']
 dest=(P/'RESULTS.md' if mode=='formal' else o/'RESULTS_wire.md')
 with dest.open('x',encoding='utf8') as fp:fp.write('\n'.join(t)+'\n')
 print([(v['role'],round(v['mean'],6),v['returned'],v['rescued'],v['wrongly_saved']) for v in table])
if __name__=='__main__':main()
