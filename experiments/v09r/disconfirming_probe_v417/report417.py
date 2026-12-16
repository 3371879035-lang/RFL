"""All blind-stratum and paired statistics; judges used only after whole-window seals."""
from pathlib import Path
import numpy as np, json,gzip,hashlib,sys
from collections import Counter
P=Path(__file__).resolve().parent;OPEN=('v416','local','masked','random','terminal','classic');SUP=('local','masked','random','terminal','recheck_old','check_other')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def add(cs):
 d=Counter()
 for c in cs:d.update(c)
 return dict(d)
def hid(x):return hashlib.sha256(x.read_bytes()).hexdigest()
def val(x,j,key='utility8'):return x[key][x['targets'].index(j)]/8 if j>=0 else 0.
def jsdiv(a,b):
 a=np.array(a);b=np.array(b);m=(a+b)/2
 return float((np.sum(a*np.log(a/m))+np.sum(b*np.log(b/m)))/2)
def stats(rows,group):
 roles=SUP if group=='supported' else OPEN;co={};vs={};detail={};N=len(rows)
 if N==0:return {}
 for a in ('base',*roles):
  U=[];G=[];d=[];dg=[];first=Counter();cnt=Counter();v1=[];v2=[];ids=[]
  for x in rows:
   b=x['base'];j=b if a=='base' else x['locks'][a];u=val(x,j);old=val(x,b);g=val(x,j,'goal8');delta=u-old;u8=lambda jj,ix: x['halves'][x['targets'].index(jj)][ix]/4 if jj>=0 else 0.
   U.append(u);G.append(g);d.append(delta);dg.append(g-val(x,b,'goal8'));v1.append(u8(j,0));v2.append(u8(j,1));ids.append(x['i']);ac=x['bill'].get(a,{})
   cnt.update(steps=ac.get('steps',0),tickets=ac.get('tickets',0),allocated=ac.get('tickets',0)>0,confirmed=ac.get('tickets',0)==2,action_change=j!=b,retained=j>=0,withdraw=b>=0 and j==-1,switch=b>=0 and j>=0 and j!=b,positive=u>0,harmful=u<0,better_than_base=delta>0,worse_than_base=delta<0,stable_bad_old=(old<0 and b>=0),bad_old_improved=(old<0 and b>=0 and delta>0),stable_good_old=old>0,good_old_degraded=(old>0 and delta<0),miss_available=(max(x['utility8'])>0 and u<=0))
   if j!=b:cnt.update(changed_zero=delta==0)
  co[a]=dict(N=N,mean=float(np.mean(U)),relative=float(np.mean(d)),goal=float(np.mean(G)),relative_goal=float(np.mean(dg)),half1=float(np.mean(v1)),half2=float(np.mean(v2)),steps_per_case=cnt['steps']/N,**cnt);detail[a]=np.array(U)
  if a not in ('base','v416','classic','recheck_old','check_other'):
   ce=Counter();evc={};met=[];channels=Counter()
   for x in rows:
    if a not in x['trace']:continue
    t=x['trace'][a];h=x['h'];pre=t['prior_nom'];post=t['if_read'];o=t['event'];pr=np.array(t['pi']);po=np.array(t['post']);truth=np.eye(4)[h];g=t['gain'];mass=np.array(t['mass']);ch=t['channel'];channels[ch]+=1;nom=t.get('nominated');different=nom is not None and pre!=nom
    if nom is not None:assert nom==(pre if a=='masked' else post)
    ce.update(issued=1,confirmed=nom is not None,precommitted_nonconstant=len(set(t['route']))>1 if 'route' in t else t['could_flip']>1e-12,expected_possible=t['could_flip']>1e-8,read_would_differ=post!=pre,actual_nom_diff=different,probe_outside_target=t['probe'] not in x['targets'],visible_direction=ch<8 and o in (2,4),untriggered=ch<8 and o==0,no_next=ch<8 and o==1,visible_equal=ch<8 and o==3)
    e=evc.setdefault(str(o),Counter());e.update(n=1,route_changed=post!=pre);m0=float(((pr-truth)**2).sum());m1=float(((po-truth)**2).sum())
    if nom is not None:
     cf=x['utility8'][nom]-x['utility8'][pre];ce.update(nominated_future_better=cf>0,nominated_future_worse=cf<0,nominated_future_tie=cf==0,nominated_gain8=cf)
     if different:
      final0=x['base'];ce.update(actually_changed_vs_base=x['locks'][a]!=final0)
    met.append([m0,m1,-np.log(max(pr[h],1e-12)),-np.log(max(po[h],1e-12)),-np.log(max(mass[o],1e-12)),t['diff_h'],jsdiv(t['pred_h'][1],t['pred_h'][2]),float(np.abs(pr-po).sum()/2),g,t['could_flip']])
   if met:
    means=np.mean(met,axis=0);co[a]['signal']=dict(ce,channels=channels,observed=evc,**dict(zip(('prior_Brier','read_Brier','prior_NLL','read_NLL','event_NLL','between_h_TV','between_h_JS','posterior_TV','expected_gain','expected_change_probability'),map(float,means))))
 ids=np.array(ids)
 for a,ua in detail.items():
  d=detail['local']-ua;src=[]
  for i in sorted(set(ids)):
   tmp=d[ids==i];src.append(dict(i=int(i),N=int(len(tmp)),delta=float(tmp.mean()),sum=float(tmp.sum())))
  dh=sum(x['locks']['local']!=(x['base'] if a=='base' else x['locks'][a]) for x in rows)
  vs[a]=dict(mean=float(d.mean()),sum=float(d.sum()),better=int((d>0).sum()),worse=int((d<0).sum()),tied=int((d==0).sum()),changed_action=dh,sources=src,positive_sources=sum(s['delta']>0 for s in src),negative_sources=sum(s['delta']<0 for s in src),zero_sources=sum(s['delta']==0 for s in src))
 examples={};flow=Counter()
 for x in rows:
  if 'local' not in x['trace']:continue
  t=x['trace']['local'];z=x['trace']['masked'];assert t['probe']==z['probe'] and t['receipt']==z['receipt'] and t['event']==z['event'] and t['mass']==z['mass'];ln=t.get('nominated');mn=z.get('nominated');left=x['locks']['local'];other=x['locks']['masked'];K=x['base'];future=val(x,left)-val(x,other)
  if ln is not None:
   flow.update(completed=1,nominated_differ=ln!=mn,kept_differ=left!=other,better=float(future)>0,worse=future<0,second_cost_same_confirm=ln==mn,eligible_to_change=ln!=mn)
  kk=(['beneficial_read'] if future>0 else ['harmful_read'] if future<0 else [])+(['撤回'] if K>=0 and left==-1 else [])+(['改选'] if K>=0 and left>=0 and left!=K else [])+(['模型改问但两组最后相同'] if ln is not None and ln!=mn and left==other else [])
  if not kk and '首个已确认示例' not in examples and ln is not None:kk=['首个已确认示例']
  for what in kk:
   if what not in examples:
    examples[what]=dict(i=x['i'],k=x['k'],w=x['w'],u=x['u'],rt=x['rt'],initial=K,programs=x['targets'],whole=x['whole'],future=[v/8 for v in x['utility8']],probe=t['probe'],channel=t['channel'],event=t['event'],mass=t['mass'],h_left=t['pred_h'][1],h_right=t['pred_h'][2],prior=t['pi'],posterior=t['post'],pre=mn,post=ln,confirm_if_read=t.get('confirmed'),confirm_if_mask=z.get('confirmed'),final_read=left,final_mask=other)
 opp=dict(has_good_candidate=sum(max(x['utility8'])>0 for x in rows),has_adverse=sum(min(x['utility8'])<0 for x in rows),both_mean_zero=sum(not any(x['utility8']) for x in rows),empirical_h=dict(Counter(x['h'] for x in rows)))
 return dict(arms=co,paired=vs,paired_route=flow,opportunity=opp,examples=examples)
def main(wire):
 ex=P/('wire_exam' if wire else 'exam1');m=read(ex/'audit.json');fit=P/('wire_fit' if wire else 'fit1');s=P/('wire_practice' if wire else 'practice1');assert m['complete'];rows=[]
 for rr in m['workers']:
  path=ex/'stored'/f"{rr['i']}.json.gz";assert hid(path)==rr['shard']
  with gzip.open(path,'rt',encoding='utf8') as f:rows+=json.load(f)
 pra=read(s/'exit.json');fm=read(fit/'exit.json');cnt=add(x['counts'] for x in m['workers']);e={'wire':wire,'n':cnt,'blind_wall':read(ex/'exit.json')['wall'],'physical':add(x['physical'] for x in m['workers']),'common_cost':add(x['other_cost'] for x in m['workers']),'train':dict(practice_wall=pra['wall'],counts=add(x['counts'] for x in pra['workers']),physical=add(x['physical'] for x in pra['workers']),waves=[x['waves'] for x in pra['workers']],fit=fm)}
 for nm,inc in [('open',0),('supported',1)]:e[nm]=stats([x for x in rows if x['inc']==inc],nm)
 assert len(rows)==cnt['eligible'] and e['open']['arms']['local']['tickets']==cnt['open_tickets_per_arm']
 if cnt['supported']:assert e['supported']['arms']['local']['tickets']==2*cnt['supported']
 write(ex/'findings.json',e);print('matched causal read contrast; observational ranking of future alternatives',[(nm,e[nm]['paired']['masked']['mean'],e[nm]['paired_route']) for nm in ('open','supported') if e[nm]])
 if wire:return
 name=dict(base='不追加（低成本）',local='自选局部探针，读取实际观测',masked='同探针同观测，但确认对象事先定好',random='随机合法探针＋学选分量并读取',terminal='自选探针，但只问终局效用',classic='配对同案，V416 两步选择＋共同确认',v416='原 V416 自主分票与留用',recheck_old='连续复试旧案',check_other='先查旧案，再整体验证另一项')
 lines=['# V417｜识别值得验证的差异，是否真的改变了行动？','',
 '普通对局失败之后共用三次实际整条操作。模型提出可核验的条件预测，从两个整条改法和六条合法单操作的并集中选探针，自己选下一个共同可见状态的分量。不操纵随机扰动。全窗决策封存以后才用八个普通扰动检验最终整条行动。下列“效用”是相对同扰动原操作的有向差，不是胜率，也不是原因概率。','',
 f"新增普通练习 {e['train']['counts']['ordinary']:,} 个，对 {e['train']['counts']['eligible']:,} 个可调查案例做 {e['train']['counts']['diagnoses']:,} 次探针、{e['train']['counts']['confirmations']:,} 次普通整条确认和 {e['train']['counts']['judgments']:,} 次不同扰动的未来考察。采集墙钟 {pra['wall']/60:.2f} 分钟。按板保留 {fm['valid']:,} 案验证，拟合 {fm['train']:,} 案，实际接触 {fm['unique']:,} 个不同拟合案例；{fm['params']:,} 个参数，{fm['steps']:,} 次优化，拟合含四次验证和导出 {fm['wall']/60:.2f} 分钟。",'','|训练轮数|预定练习验证指标（越低越好）|','|---:|---:|']+[f"|{q['epoch']}|{q['score']:.6f}|" for q in fm['snapshots']]+['',f"只按上述指标选第 {fm['epoch']} 轮。新盲测 {cnt['ordinary']:,} 普通首局、{cnt['eligible']:,} 可调查失败，八个来源、两条任务线。真实共执行 {e['physical']['episodes']:,} 个物理回合和 {e['physical']['steps']:,} 个环境步（含参照、共享执行、独立评价），不是独立样本数。"]
 for nm,ti in [('open','三次后仍未决：相同跨案总预算'),('supported','三次后已有暂定正改法：另算的两票复核')]:
  v=e[nm];A=v['arms'];lines+=['','## '+ti,'',f"全部 {A['base']['N']:,} 个案例都计入。增加组各花 {A['local']['tickets']:,} 张票。每票含同扰动原操作、参照和一个实际执行候选，计实步；确认票与探针票扰动分开，评价不占行动预算。",'','|条件|相对原操作的平均终局效用|相对初始决定增加|目标位平均变化（相对原操作）|比初始决定更好/更差案数|追加步/案|','|---|---:|---:|---:|---:|---:|']
  for a,q in A.items():lines.append(f"|{name[a]}|{q['mean']:+.6f}|{q['relative']:+.6f}|{q['goal']:+.6f}|{q['better_than_base']}/{q['worse_than_base']}|{q['steps_per_case']:.2f}|")
  lines+=['','|完整局部读 vs 对照|平均效用差/案|最终动作不同|读后更好/更差/平|来源正/负/零|','|---|---:|---:|---:|---:|']
  for a,q in v['paired'].items():
   if a!='local':lines.append(f"|{name[a]}|{q['mean']:+.6f}|{q['changed_action']}|{q['better']}/{q['worse']}/{q['tied']}|{q['positive_sources']}/{q['negative_sources']}/{q['zero_sources']}|")
  sg=A['local']['signal'];fl=v['paired_route']
  lines+=['',f"在 {sg['issued']} 个真探针中，{sg['probe_outside_target']} 次选择不等于两个目标整条改法的其他操作。分量选择（0起算）{dict(sg['channels'])}。在四个暂时解释上，读前/读后的Brier为 {sg['prior_Brier']:.5f}/{sg['read_Brier']:.5f}（越低越好），平均信念总变差 {sg['posterior_TV']:.4f}。未触发/没有共同下一步/比较分量不变/有方向变化：{sg['untriggered']}/{sg['no_next']}/{sg['visible_equal']}/{sg['visible_direction']}。",f"同一探针同一历史：{fl['completed']} 个包付费完整确认；{fl['nominated_differ']} 个因读取局部事实改变了要确认的整条行动；{fl['kept_differ']} 个最终留用不同，八次未来均值上 {fl['better']} 好、{fl['worse']} 差。预测的差别不是自动改写。"]
  if nm=='supported':lines+=['',f"完整读取组撤回 {A['local']['withdraw']} 个、改选 {A['local']['switch']} 个；均为确有初始正证据的真实案例。对已知（仅评价端）未来均值为负的初始改法，改善 {A['local']['bad_old_improved']}/{A['local']['stable_bad_old']} 个；对初始均值为正的改法，退步 {A['local']['good_old_degraded']}/{A['local']['stable_good_old']} 个。不是把所有撤回都算成好事。"]
 lines+=['','## 回执到底改变了什么（对照配对示例）','']
 for nm in ('open','supported'):
  for typ,x in e[nm]['examples'].items():
   if typ=='首个已确认示例' and len(e[nm]['examples'])>1:continue
   lines.append(f"- {nm} / {typ}：源{x['i']}/{x['k']}/窗口{x['w']}/{x['u']}；已有{x['initial']}，候选 ID {x['programs']}。探针{x['probe']}问分量{x['channel']}，实际类别{x['event']}。不读/读取拟确认的候选下标 {x['pre']}/{x['post']}，各在新扰动整条实做之后，真正留下的程序 ID {x['final_mask']}/{x['final_read']}（−1 为原操作）。两个备选另八次的均值 {x['future']}。")
 lines+=['','## 证据边界','',
 '探针在同一模拟任务上实际执行；下一个观测相对同扰动原操作的差异来自一对实跑，现实中没有这种配对条件时不能照搬。四项假设是两种行动在有限未来扰动下的相对适用性，不是找出了隐藏根因。底层候选语言、确认后的经验合并规则、两票包与来源类型人为规定；主要对照没有重新跑全部纯 RL 或旧奖惩实验。复核初始已采用方案是单独预算的实验，不是原分配器自主把票给这些案例。八个来源共享一次拟合，不能把数十万物理回合认作同等数量独立研究。','',
 '入口：MODEL.md、PROTOCOL.md、FIT.md、fit1/exit.json、exam1/findings.json；exam1/audit.json 和对应 capture 提供时序、原始物理轨迹、半程记忆及锁定记录。']
 (P/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main(len(sys.argv)>1 and sys.argv[1]=='wire')

