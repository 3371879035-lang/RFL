"""Outcome, actual practice and decision pathways from independently replayed stored evidence."""
from pathlib import Path
import sys,json,gzip,hashlib
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent
from scheduler416 import AR
def read(p):return json.loads(p.read_text(encoding='utf8'))
def wr(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def total(z):
 o=Counter()
 for q in z:o.update(q)
 return o
def deep(rr,p,k=None):return total(r[p] if k is None else r[p][k] for r in rr)
def main(wire):
 ex=P/('wire_exam' if wire else 'exam1');pr=P/('wire_practice' if wire else 'practice1');fit=P/('wire_fit' if wire else 'fit1')
 meta=read(ex/'audit.json');rr=meta['sources'];assert meta['complete']
 stored=[]
 for n,h in meta['stored'].items():
  f=ex/'stored'/n;assert hashlib.sha256(f.read_bytes()).hexdigest()==h;stored.append(read(f))
 cards=[x for sr in stored for x in sr['rows']];reads=[x for sr in stored for x in sr['changes']];n=len(cards);arms={};paired={}
 cnt=deep(rr,'counts');cost=deep(rr,'cost');op=deep(rr,'op');phy=deep(rr,'physical')
 for a in ('base',*AR):
  s=deep(rr,'arms',a);s['max_age']=max(r['arms'][a].get('max_age',0) for r in rr)
  naive=sum(c['net8'][a] for c in cards);assert s['net8']==naive and s['goal8']==sum(c['goal8'][a] for c in cards);s.update({})
  result=dict(s);result.update(net=s['net8']/8/n,goal=s['goal8']/8/n,per_ticket=(s['open_net8']/8/s['tickets'] if s.get('tickets') else None),steps_per_failure=(cost['ordinary_steps']+cost['base_diagnostic_steps']+s.get('extra_steps',0))/n,unvisited=cnt['opened']-s.get('first_visit',0))
  arms[a]=result
  arows=[]
  for r in rr:
   i=r['i'];T=[c for c in cards if c['src']==i];d=np.array([(c['net8']['learn']-c['net8'][a]) for c in T],int)
   arows.append(dict(i=i,N=len(d),better=int((d>0).sum()),worse=int((d<0).sum()),tie=int((d==0).sum()),delta8=int(d.sum()),mean=float(d.mean()/8)))
  sgn=[int(np.sign(q['delta8'])) for q in arows];paired[a]=dict(by_source=arows,pos=sgn.count(1),neg=sgn.count(-1),zero=sgn.count(0),better=sum(q['better'] for q in arows),worse=sum(q['worse'] for q in arows),tied=sum(q['tie'] for q in arows),delta=sum(q['delta8'] for q in arows)/8/n)
  if a not in ('base','learn'):
   s0=deep(rr,'vs',a);assert [paired[a][s] for s in ('better','worse','tied')]==[s0[s] for s in ('better','worse','tie')]
 assert n==cnt['eligible'] and len(reads)==arms['learn']['first_visit'] and len(set(arms[a]['tickets'] for a in AR))==1
 cal={}
 for name in ('all','terminal','local','other'):
  xs=[x for x in reads if name=='all' or x['mode']==name]
  if xs:cal[name]=dict(n=len(xs),marg_mse=np.mean([x['mse_mask'] for x in xs]),reading_mse=np.mean([x['mse_read'] for x in xs]),mean_abs_shift=np.mean([x['mean_move'] for x in xs]),up=sum(x['up'] for x in xs),down=sum(x['down'] for x in xs),nomination_changes=sum(x['side_changed'] for x in xs),priority_up=sum(x['priority_shift']>0 for x in xs),priority_down=sum(x['priority_shift']<0 for x in xs))
 def gain(x):return ((x['ys']+[0])[x['final']]-(x['ys']+[0])[x['sel']])/8
 examples={}
 queries={'revised_help':lambda x:x['n']==2 and x['sel']!=x['final'] and gain(x)>0,
          'revised_hurt':lambda x:x['n']==2 and x['sel']!=x['final'] and gain(x)<0,
          'rescued':lambda x:x['final']!=-1 and x['ys'][x['final']]>0,
          'wrong':lambda x:x['final']!=-1 and x['ys'][x['final']]<0,
          'still_missed':lambda x:x['n']==2 and x['final']==-1 and max(x['ys'])>0}
 for name,pred in queries.items():
  x=next((x for x in reads if pred(x)),None)
  if x:
   folder=ex/'capture'/str(x['src'])/f"window_{x['w']}_{x['track']}";r=read(folder/'records.json')['rows'][x['u']]
   from itertools import combinations
   opts=r['opts'];ps=[(j,) for j in range(6)]+[tuple(sorted((j,k),key=lambda xx:opts[xx][0])) for j,k in combinations(range(6),2) if opts[j][0]!=opts[k][0]];m=[r['f']['pre'],r['f']['other']]
   examples[name]=dict(src=x['src'],window=x['w'],track=x['track'],uid=x['u'],task=r['rt'],candidates=[[opts[j] for j in ps[k]] for k in m],ids=m,initial_tests=[(r[j],r[nn]['y'][str(r[j])]) for j,nn in zip(('q','a','b'),('one','two','three'))],later_side=x['act'],public_receipts=x['seen'],first_keep=x['sel'],last_keep=x['final'],independent_future=[v/8 for v in x['ys']],second_gain=gain(x))
 fitm=read(fit/'exit.json');ps0=read(pr/'exit.json');pa=read(pr/'audit.json')
 ixp=set()
 for q in pr.glob('practice_*.npz'):
  with np.load(q) as fd:ixp.update(map(int,fd['ids']))
 ixb={int(c['rt']) for c in cards};joint=len(ixp&ixb)
 # Within sampling namespaces numerically equal source-local ordinal is allowed; actual physical root IDs must not cross phases.
 assert joint==0
 out=dict(complete=True,wire=wire,train=dict(counts=deep(ps0['workers'],'counts'),physical=deep(pa['sources'],'physical'),wall=ps0['wall'],wave=[r['waves'] for r in ps0['workers']],fit=fitm,practice_and_blind_eligible_id_overlap=joint),blind=dict(counts=cnt,opportunity=op,cost=cost,physical=phy,wall=read(ex/'exit.json')['wall'],arms=arms,paired=paired,reading=cal,examples=examples))
 wr(ex/'findings.json',out)
 if wire:return
 F=fitm;C=ps0['workers'];ca=out['train']['counts'];block=['# V416｜没有坐实的解释，能否在下一局之后回来再试？','',
 '每条任务线先对每个可调查失败做三次完整尝试。若还没有依据改原方案，把两种改法和实际证据留下；如果后续愿意为它付费，就回到原案例在新扰动上再做一次。所有等预算组都可以保留原案、提拔、换掉或撤回候选。八次未来考验只在整窗决定锁定后揭示；效用是相对同扰动原操作的有向差，不是得分百分比。','',
 '## 实际数据与训练','',f"- 新普通首局 {ca['ordinary']:,}，可调查失败 {ca['eligible']:,}，未决 {ca['opened']:,}。两种方案都真正做了，新增复试候选执行 {ca['pilot']:,} 次、与其分开的训练结果采集 {ca['judgment']:,} 次。采集墙钟 {ps0['wall']/60:.2f} 分钟。",f"- 分板而非分回执：拟合 {F['training']:,} 张卡，保留验证 {F['validation']:,} 张；实际接触 {F['unique_seen']:,} 个拟合案例，{F['steps']:,} 次梯度更新，{F['parameters']:,} 个可训练参数；拟合及四次校验/导出共 {F['wall']/60:.2f} 分钟。不是对全部旧网络重训。练习案例与新盲测的物理任务 ID 交集 {joint}。",'',
 '|快照（轮）|预定的持出增量价值误差，低者优先|','|---:|---:|']+[f"|{s['epoch']}|{s['validation']:.6f}| " for s in F['snapshots']]+['',f"按练习验证选第 **{F['selected']}** 轮；没看盲测再挑。",'','## 同资源的实际对照','',f"盲测 {cnt['ordinary']:,} 个首局，{cnt['eligible']:,} 个可调查失败，{cnt['opened']:,} 张未决卡；八个来源、两条任务线，每条资料流跨两批任务面板。各追加组都付 **{cnt['extra_per_arm']:,}** 次完整比较，没有轮到追加试验的案例也保留在分母里；其中 {op['last_batch']} 张在最后一批才出现，按事前时序无再试机会。",'','|方案|终局效用/可调查失败|目标位变化/可调查失败|新留用有利/不利/八次均值为零|初次/二次复试|含普通首局的行动环境步/失败|','|---|---:|---:|---:|---:|---:|']
 names={'base':'三次后停止（较低成本）','learn':'学习试验价值＋读取回执','book':'同权重，但分配下一票时不读首张复试回执','uniform':'均匀抽未决卡＋学得的候选','balanced':'优先未试卡、均衡练习＋学得的候选','repeat':'同一均衡次序＋重试原 B','myopic':'仅看一票的增量价值','likely':'看谁未来表现最好，不估试验增量'}
 for a,v in arms.items():block.append(f"|{names[a]}|{v['net']:+.6f}|{v['goal']:+.6f}|{v['open_good']}/{v['open_bad']}/{v['open_flat']}|{v.get('first_visit',0)}/{v.get('second_visit',0)}|{v['steps_per_failure']:.2f}|")
 block+=['','“新留用”只数追加试验后不同于原操作的卡，不把原三票就已决定的成绩算给新模块；未来均值零不是无反馈。每一张票包括同扰动原操作、参照和完整候选；不同组总步数可以不同，计入上表。评判用的扰动不计入行动预算。','','### 完整模型相对每种基线的逐案配对','','|对照|效用差/失败|更好/更差/相同的案例|来源均差正/负/零|','|---|---:|---:|---:|']
 for a,q in paired.items():
  if a!='learn':block.append(f"|{names[a]}|{q['delta']:+.6f}|{q['better']}/{q['worse']}/{q['tied']}|{q['pos']}/{q['neg']}/{q['zero']}|")
 aa=arms['learn'];ca0=cal['all'];block+=['','## 哪一环真正用了反馈？','',f"- 重载前半面板的记忆后，后半面板实际付费回访旧卡 **{aa['old_panel']}** 次。模型在复试中提拔 {aa['promote']} 次、撤回 {aa['withdraw']} 次、由候选换到另一候选 {aa['switch']} 次。保留的记忆含不利/中性证据，不等于批准更新。",f"- 在完整模型真实到达的同一状态上，只遮住首张复试的结果，{aa['shadow_changed']}/{aa['tickets']} 个实际分票决定（案例或候选）会不同。这是同状态决策差异，不是这些决定的效果估计。效果由上面的独立对照给出。",f"- {ca0['n']} 张有首张复试的卡，针对两种候选的独立未来均值，读回执/不读的预测 MSE 分别为 {ca0['reading_mse']:.5f}/{ca0['marg_mse']:.5f}。两候选共 {ca0['up']} 个预期向上、{ca0['down']} 个向下；首选下一个候选发生变化 {ca0['nomination_changes']} 张。这只代表该分配器到达的状态，不代表所有卡。",f"- 事后观察者实际测遍未决卡的两种方案：{op['at_least_one_good']} 张有至少一种未来八次平均较好，{op['at_least_one_bad']} 张有至少一种较差。完整模型未留下正改进的潜在有利卡 {aa['missed_good']} 张（包括时间窗内没能再试的）。此诊断不是给学习器的答案。",'','## 实际轨迹样本（按记录先后选第一例，不代表比例）','']
 for name,x in examples.items():
  block.append(f"- {name}：来源 {x['src']} / {x['track']} / 窗 {x['window']} / {x['uid']}。实际复试候选下标 {x['later_side']}；公开回执 [局部变化类, 终局效用差, 目标位差]：{x['public_receipts']}；首试后留用 {x['first_keep']} → 全窗锁定 {x['last_keep']}（−1 是原操作）。锁定后两候选未来均值 {x['independent_future']}。")
 block+=['','## 边界','',f"盲测物理原生执行 {phy['episodes']:,} 回合、{phy['steps']:,} 环境步，包括共享参照、候选及锁定后的未来测量；不是独立科学样本数。对照共享初始经验、模型、动作权限、留用规则和总票数。结果是一次拟合的八来源有限模拟，不证明普遍更好，不测跨陌生环境迁移。材料里的“猜想”是可执行的局部条件改法，不是自然语言或根因真值。候选语言、每卡至多两票和留用规则仍由人定义；跨面板回访原任务，不等于已经把某案修正迁移到另一个新任务。",'','可审阅产物：同目录 MODEL.md、PROTOCOL.md、LEARNING.md、fit1/exit.json、exam1/findings.json、exam1/audit.json；原始按时序记录、保存的半程记忆和实际锁定列表在 exam1/capture。']
 (P/'RESULTS.md').write_text('\n'.join(block)+'\n',encoding='utf8')
if __name__=='__main__':main(len(sys.argv)>1 and sys.argv[1]=='wire')

