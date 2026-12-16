from pathlib import Path
import sys,json,gzip,hashlib
import numpy as np
from collections import Counter
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B.parent))
from report417 import add,read,write,hid
names={'base':'原行动或原有改法（不追加）','empirical':'V417 证据均值','hidden':'学得的留用规则，不读最后一张回执','read':'同一留用规则，读最后一张实测回执'}
def group(xs):
 if not xs:return None
 N=len(xs);scores={};arms={};pair={};ce=Counter();cal={};eg={}
 for a in names:
  counts=Counter();U=[];G=[];d=[];moves=[]
  for x in xs:
   t=x['targets'];inc=x['initial'];j=x['nom'];J=(inc if a=='base' else x['locks'][a]);u=lambda j:0.0 if j<0 else x['U16'][t.index(j)]/16
   delta=u(J)-u(inc);U.append(u(J));G.append(0 if J<0 else x['G16'][t.index(J)]/16);d.append(delta);moves.append(J);counts.update(adopted_new=J>=0 and J!=inc,withdraw=inc>=0 and J==-1,changed=J!=inc,better=delta>0,worse=delta<0,old_was_bad=u(inc)<0,improved_old_bad=u(inc)<0 and delta>0,old_was_good=u(inc)>0,hurt_old_good=u(inc)>0 and delta<0,
    tested_favorable=u(t[j])>u(inc),missed_confirmed_favorable=u(t[j])>u(inc) and J!=t[j],adopted_confirmed_adverse=u(t[j])<u(inc) and J==t[j])
  arms[a]=dict(counts,N=N,mean=float(np.mean(U)),goal=float(np.mean(G)),increment=float(np.mean(d)));scores[a]=(np.array(U),np.array(moves))
 ids=np.array([x['i'] for x in xs])
 for a in names:
  d=scores['read'][0]-scores[a][0];act=scores['read'][1]!=scores[a][1];sr=[float(d[ids==i].mean()) for i in sorted(set(ids))]
  pair[a]=dict(delta=float(d.mean()),sum=float(d.sum()),action_changed=int(act.sum()),better=int((d>0).sum()),worse=int((d<0).sum()),tie=int((d==0).sum()),sources=sr,pos=sum(x>0 for x in sr),neg=sum(x<0 for x in sr),zero=sr.count(0.0))
 for ix,x in enumerate(xs):
  u=np.array(x['U16'])/16;h=np.asarray(x['vh']);v=np.asarray(x['vr']);j=x['nom'];sg=x['cf'][1];diff=scores['read'][0][ix]-scores['hidden'][0][ix];q=ce.setdefault(str(sg),Counter());q.update(n=1,changed=int(scores['read'][1][ix]!=scores['hidden'][1][ix]),better=int(diff>0),worse=int(diff<0),judgment_up=int(v[j]>h[j]),judgment_down=int(v[j]<h[j]))
  if diff!=0:
   typ='helped' if diff>0 else 'harmed'
   if typ not in eg:eg[typ]=dict(i=x['i'],k=x['k'],w=x['w'],h=x['h'],initial=x['initial'],programs=x['targets'],nom=j,ordinary_receipt=x['cf'],belief_before=h.tolist(),belief_after=v.tolist(),original_rule=x['locks']['empirical'],before_action=x['locks']['hidden'],after_action=x['locks']['read'],independent_future=u.tolist())
  cal.setdefault('h',[]).append(float(np.mean((h-u)**2)));cal.setdefault('r',[]).append(float(np.mean((v-u)**2)))
 return dict(arms=arms,paired_read_vs=pair,by_last_receipt=ce,mean_MSE_hidden=float(np.mean(cal['h'])),mean_MSE_read=float(np.mean(cal['r'])),examples=eg)
def go(wire):
 out=B/('wire' if wire else 'exam1');au=read(out/'audit.json');assert au['complete'];rr=[]
 for s in au['workers']:
  p=out/'stored'/f"{s['i']}.json.gz";assert hid(p)==s['shard']
  with gzip.open(p,'rt',encoding='utf8') as f:rr.extend(json.load(f))
 E=dict(counts=add(x['counts'] for x in au['workers']),fit=read(B/'fit1'/'exit.json'),physical=add(x['physical'] for x in au['workers']),bill=add(x['bill'] for x in au['workers']),wall=read(out/'exit.json')['wall'],open=group([x for x in rr if x['initial']<0]),supported=group([x for x in rr if x['initial']>=0]));write(out/'findings.json',E);print([(nm,E[nm]['paired_read_vs']['empirical']['delta'],E[nm]['paired_read_vs']['hidden']['delta']) for nm in ('open','supported') if E[nm]])
 if wire:return
 txt=['# V417b｜都真正体验过之后，模型有没有更好地使用那次结果？','',f"只替换最后的行动选择模块：{E['fit']['parameters']} 个从实测学习的线性读出参数（有条件交互，旧神经网络冻结）；{E['fit']['train']} 练习案例，{E['fit']['valid']} 个案例按面板留出验证，选 L2={E['fit']['ridge']}，从实际证据构造读出并求解用时 {E['fit']['wall']/60:.2f} 分钟。目标是独立真实未来效用而不是硬胜负标签。与主实验的架构和覆盖面分别报告。",'',f"新流 {E['counts']['ordinary']:,} 个普通任务，{E['counts']['eligible']:,} 个可调查失败。每个失败在三组中做同一探针、读同一局部反馈、确认同一个整条行动；每组各 {E['counts']['tickets_per_arm']:,} 张追加票、{E['bill']['extra']:,} 个追加环境步。遮挡组最终选择在普通确认开始前额外封存，但也付费实际执行；不读该张回执并不是不实践。锁定后用16个独立普通扰动考察两种整条。物理执行 {E['physical']['episodes']:,} 回合 / {E['physical']['steps']:,} 步，包含参照、测量与共享。"]
 for nm,title in [('open','初始未决'),('supported','初始已留用')]:
  q=E[nm];txt+=['','## '+title,'','|最终留用规则|相对原操作的平均效用|相对进入复试时的平均改善|改变的行动|相对进入时更好/更差|','|---|---:|---:|---:|---:|']
  for a,d in q['arms'].items():txt.append(f"|{names[a]}|{d['mean']:+.6f}|{d['increment']:+.6f}|{d['changed']}|{d['better']}/{d['worse']}|")
  for a in ('empirical','hidden'):
   d=q['paired_read_vs'][a];txt.append(f"\n完整读取 vs {names[a]}：平均差 {d['delta']:+.6f}，{d['action_changed']} 个最终行动不同，16次实测均值上 {d['better']}好/{d['worse']}差/{d['tie']}平；8来源正/负/零 {d['pos']}/{d['neg']}/{d['zero']}。")
  txt+=['',f"同一头读取/遮挡最后回执的两候选效用预测 MSE（越低越好）：{q['mean_MSE_read']:.6f}/{q['mean_MSE_hidden']:.6f}。", '']
  for a,x in q['examples'].items():txt.append(f"例 {a}：源{x['i']} / {x['k']} / 板{x['w']} / {x['h']}，整条正常确认回执(局部变化类别,终局差,目标差) {x['ordinary_receipt']}。遮挡/读后最后保留 ID {x['before_action']}/{x['after_action']}（−1原操作）；可选程序 {x['programs']} 的16次未来均值 {x['independent_future']}。")
 txt+=['','## 边界','这是同两张实试票的最终决策对照，不是重新检验 V416 的跨卡稀缺预算优势。新旧规则之间同时改变了利用历史和保留改法的方式；只能把“同权重读/不读最后实际回执”的差额归到此次读取。正值不保证普遍获益，改变行动也可能有害。没有从未验证的全新方案直接改写；没有在新盲测上调参数。']
 (B/'RESULTS.md').write_text('\n'.join(txt)+'\n',encoding='utf8')
if __name__=='__main__':go(len(sys.argv)>1 and sys.argv[1]=='wire')

