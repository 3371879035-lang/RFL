"""Read-only synthesis of frozen out-of-panel trials. Zero new training or environment episodes."""
from pathlib import Path
import csv,json
from collections import Counter,defaultdict
E=Path(__file__).resolve().parent
def J(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=1)
def csvw(name,head,body):
 with (E/name).open('x',newline='',encoding='utf-8-sig') as f:w=csv.writer(f);w.writerow(head);w.writerows(body)
def appdiag(r):
 dirs=J(r/'start.json')['cfg']['sources'];N=J(r/'start.json')['cfg']['blind_panels'];out=defaultdict(Counter);per=defaultdict(Counter);sc=defaultdict(Counter);oracle_ex={};ids={}
 for s in dirs:
  d=r/str(s);nat=J(d/'summary.json');sel=J(d/'chosen_before_blind.json')
  for key,row in nat['stats']['blind'].items():
   sc[key].update(row);sc[key]['adopted_sources']+=int(sel[key])
  for j in range(N):
   loc=d/f'{j:03}_blind';a=J(loc/'before_tasks.json');v=J(loc/'paired_feedback.json')
   for k,pr in a.items():
    cc=pr['candidate_cells'];ix=defaultdict(list)
    for i,(h,z) in enumerate(cc):ix[h].append((z,v[k][str(i)]['delta']))
    for h in range(len(pr['roots'])):
     options=ix.get(h,[]);diff={z:y for z,y in options};diff[-1]=0;cap=max(diff.values());neg=min(diff.values());truth=pr['command'][str(h)]
     op=out[k+'/feasible'];op.update(n=1,none_left=int(not options),opportunities=int(cap>0),some_harm_no_better=int(cap<=0 and neg<0),all_equal=int(cap==neg==0),both_help_and_harm=int(cap>0 and neg<0),ceiling=cap,cells=len(options),improving_cells=sum(y>0 for _,y in options),damaging_cells=sum(y<0 for _,y in options))
     for nm,P in truth['pred'].items():
      if not options:continue
      values=[row[0] for row in P];best=options[max(range(len(values)),key=lambda i:values[i])][0];pick=truth['cmd'][nm];top=diff[best];actual=diff[pick];n=k+'/'+nm;q=out[n];m=per[str(s)+'/'+n];assert pick in (-1,best);items=dict(eligible=1,available=int(cap>0),realized_help=int(actual>0),good_rank_but_declined=int(cap>0 and top>0 and pick<0),wrong_rank_when_possible=int(cap>0 and top<=0),missed_higher=int(cap>actual and actual>0),adopted_wrong=int(actual<0),harmed_when_nothing_better=int(cap==0 and actual<0),no_better_but_holds=int(cap==0 and pick<0),net=actual);q.update(items);m.update(items)
      if cap>0 and (actual<=0) and n not in oracle_ex:oracle_ex[n]=dict(source=s,panel=j,root=pr['roots'][h],tried=options,top=best,submitted=pick,pred=P)
 for k,v in out.items():
  if not k.endswith('/feasible'):assert v['available']==v['realized_help']+v['good_rank_but_declined']+v['wrong_rank_when_possible']
 return dict(source=per,diagnosis=out,full=sc,examples=oracle_ex)
def main():
 r=E/'run1';a=E/'app1';g=J(r/'readout2/summary.json');h=J(a/'readout3/summary.json');q=J(r/'question_effects/summary.json');c=J(r/'start.json')['cfg'];ss=c['sources'];x=appdiag(a);save(E/'applicability_diagnosis.json',x)
 phases=['initial','min_10','min_20','frozen'];names=['directed','practice','directed/weights','inherited','directed/early_only','directed/late_only','directed/draft','directed/refine','directed/selected','practice/selected']
 records=[];snap=[]
 for si in ss:
  v=J(r/'readout2'/(str(si)+'.json'));n=J(a/'readout3'/(str(si)+'.json'))
  for k in ('U','T'):
   for nm in names:
    row=v['policy']['blind/'+k+'/'+nm];ek=k+'/'+nm;records.append(['A',si,k,nm,row['n'],row['relative'],row['help'],row['hurt'],'vs original frozen 4-head'])
   for nm in ('directed','practice'):
    for t in phases:
     row=v['policy']['blind/'+k+'/'+nm+'/'+t];snap.append([si,k,nm,t,row['n'],row['relative'],row['help'],row['hurt']])
   for nm in ('uniform','failed_only','pooled','ipw','plugin','augmented','original_gate','unconditional','hold'):
    for mode in ('blind','deployed'):
     row=n['classified'][mode][k+'/'+nm];records.append(['B '+mode,si,k,nm,row['n'],row['delta'],row['higher'],row['lower'],'vs own minute-10 retained programme'])
 csvw('by_source.csv',['study','source','history','method','tasks','delta','help','harm','reference'],records);csvw('snapshots.csv',['source','history','method','snapshot','tasks','delta','help','harm'],snap)
 md=['# V394｜实测表','', 'A 与 B 使用不同的新起点和参照，不能把两张表的净差相减。U、T 是同八个来源的两份相关历史，也不是16个独立世界。每行的净差是有符号配对结果总和，丢既有目标记−1，无损补上当前目标记+1，其他记0；一次改动前后可相差2。','', '## A：同批新任务，冻结完整程序相对原四个预测头','', '| 程序 | U：变好 / 变差 / 净 | T：变好 / 变差 / 净 |','|---|---:|---:|']
 def cell(row,f=('help','hurt','relative')):return f"{row[f[0]]} / {row[f[1]]} / {row[f[2]]:+d}"
 alln={'directed':'按失败调查、完整程序','practice':'同预算随机补练、完整程序','directed/weights':'同样实试后仅重估原四头权重','inherited':'固定的更早控制器','directed/early_only':'末代仅执行前一步修改','directed/late_only':'末代仅执行后一步修改','directed/draft':'含最后原提案','directed/refine':'含最后修订提案','directed/selected':'单独试用后选出的定向组方案','practice/selected':'单独试用后选出的补练组方案'}
 for nm in names:md.append('| '+alln[nm]+' | '+' | '.join(cell(g['policy']['blind/'+k+'/'+nm]) for k in ('U','T'))+' |')
 md+=['','同批留出各时间点的完整程序，不是把后面遇到的任务与前面遇到的不同任务相减：','','|历史 / 路线| 0 分 | 10 分 | 20 分 | 末代 |','|---|---:|---:|---:|---:|']
 for k in ('U','T'):
  for nm in ('directed','practice'):
   md+=['| '+k+' / '+alln[nm]+' | '+' | '.join(cell(g['policy']['blind/'+k+'/'+nm+'/'+p]) for p in phases)+' |']
 md+=['','## B：从实际付费试验学习这些提案什么时候可以推广','', '表前半为冻结各学习者直接在留出起点行动；后半为在独立试用批严格优于原程序才部署，仍在同一留出比较。参照是自身第10分钟保留下来的完整程序，不是实验 A 的四头基线。','', '| 适用性方法 | U：变好 / 变差 / 净 | T：变好 / 变差 / 净 | 试后部署净 U / T |','|---|---:|---:|---:|']
 names2=dict(uniform='等次数普通练习',failed_only='只用失败后的实试子集',pooled='直接合并定向实试',ipw='按实际入样率加权',plugin='只用条件模型插补',augmented='跨折插补＋实试残差',original_gate='继承原提案的适用条件',unconditional='不分条件取首个合法候选',hold='不改')
 for nm,nn in names2.items():md.append('| '+nn+' | '+' | '.join(cell(h['classified']['blind'][k+'/'+nm],('higher','lower','delta')) for k in ('U','T'))+' | '+' / '.join(str(h['classified']['deployed'][k+'/'+nm]['delta']) for k in ('U','T'))+' |')
 md+=['','## 哪一步没有用好事实？','', '下表的机会只指已经亲自跑过的这最多三个候选中确有一个会改善，不是全体可能做法。按原网络行动前输出把没有抓住的机会分为：最好候选的排序有用但预测不值得尝试；或排在首位的候选在真实结果上根本没有改善。两者与已改善互斥并合计为机会总数，不是事后调阈值。','', '|历史|判断方法|真实可改|实际改善|排对但没用|排到无改善候选|其余普通任务上所有误改¹|','|---|---|---:|---:|---:|---:|---:|']
 for k in ('U','T'):
  for nm in ('uniform','pooled','ipw','plugin','augmented'):
   row=x['diagnosis'][k+'/'+nm];md.append('| '+' | '.join(map(str,[k,names2[nm],row['available'],row['realized_help'],row['good_rank_but_declined'],row['wrong_rank_when_possible'],row['harmed_when_nothing_better']]))+' |')
 md+=['','¹ 最后一列只计该候选集合里根本没有更好改法、实际却改坏；不是所有伤害。原程序本来也不保证当前目标已经完成。','', '## 成本与复核','']
 for k in ('U','T'):
  a0=g['question'][k+'/directed'];b0=g['question'][k+'/practice'];aq=h['armcost'][k+'/directed'];bq=h['armcost'][k+'/uniform'];md.append(f"- {k}：A 定向与补练分别完成 {a0['n']:,} / {b0['n']:,} 个四路实试，干预账 {a0['bill']:,} / {b0['bill']:,} 环境步（另有两臂各自普通任务、预览和独立试用）。B 两组各付 {aq['paid']:,} / {bq['paid']:,} 次试整套方案，真实干预步数 {aq['steps']:,} / {bq['steps']:,}。")
 md+=['',f"- A 物理完整任务 {g['physical']['episodes']:,}、环境步 {g['physical']['steps']:,}；B {h['cost']['episodes']:,}、{h['cost']['steps']:,}。包含研究用参照、探索和留出；不能加起来当作独立样本，也不等于给一个部署模型的练习量。预览另记，B 为 {h['cost']['physical_preview_steps']:,} 步。",'- 首轮接线因缺 sklearn 在任何任务前停止；改为自己实现的实测有符号子群搜索，首次失败原样保存。主试验第一版只读记录核算把共用普通抽签的历史来源误当成定向组自己的；更正后只把失败触发的那一份算给定向组。B 的只读核算另修正 Python 标量和跨进程序列化，所有失败仍保留。未重跑正式交互。', '- 完整轨迹、实际提交与执行动作、每次先写下的预测、随后发生的试验结果均在对应原始目录；审阅是本地核算，不是独立科学复现。']
 (E/'TABLES.md').open('x',encoding='utf8').write('\n'.join(md)+'\n')
if __name__=='__main__':main()

