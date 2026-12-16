from audit418 import *
PATHS={'base':(),'old':('old',),'old_net':('old',),'new':('new',),'new_mask':('new',),'new_mean':('new',),'fill':('fill',),'fresh':('fresh',),'stop':('common',),'stop_mean':('common',),'optional':('common','optional'),'optional_mask':('common','optional'),'optional_mean':('common','optional'),'random':('common','random')}
SN=['old','old_net','new','new_mask','new_mean','fill','fresh'];CN=['stop','stop_mean','optional','optional_mask','optional_mean','random']
LABEL={'base':'三次后不追加','old':'原 V416','old_net':'V416 分票＋新模型留用','new':'新模型自主分票与留用','new_mask':'同自主分票，最新结果遮挡','new_mean':'同自主分票，按实测均值留用','fill':'同模型、即使报价非正也花满','fresh':'不得同案再试（票数逐批匹配）','stop':'共同第四试后就停','stop_mean':'共同第四试后按原均值停','optional':'自选是否及哪里再试','optional_mask':'同第五试但遮挡其结果','optional_mean':'同试法按原证据均值留用','random':'随机分同数第五试，模型自选方案'}
SYM=['终局−2','终局−1','零差/未触发','零差/无共同后继','零差/触发但无可见变化','零差/可见变化','终局+1','终局+2']
def val(r,a,h=None):return 0. if a<0 else (r['Y16'][a]/16 if h is None else r['halves'][h][a]/8)
def diffbody(v):
 v=np.asarray(v);return dict(n=len(v),avg=float(np.mean(v)) if len(v) else None,total=float(np.sum(v)),better=int(np.sum(v>0)),worse=int(np.sum(v<0)),tie=int(np.sum(v==0)))
def contrast(xs,a,b):
 d=[val(r,r['locks'][a])-val(r,r['locks'][b]) for r in xs];p=diffbody(d);p.update(changed=sum(r['locks'][a]!=r['locks'][b] for r in xs),sources={str(i):float(np.mean([v for r,v in zip(xs,d) if r['i']==i])) for i in sorted({r['i'] for r in xs})},halves=[float(np.mean([val(r,r['locks'][a],h)-val(r,r['locks'][b],h) for r in xs])) for h in (0,1)]);return p
def arm(xs,a):
 e=[t for r in xs for t in r['events'] if t['group'] in PATHS[a]];p=contrast(xs,a,'base');p.update(tickets=len(e),steps=sum(t['steps'] for t in e),steps_per_case=sum(t['steps'] for t in e)/len(xs),first=sum(t['dep']==0 for t in e),second=sum(t['dep']==1 for t in e),changes_to_reference=sum(r['locks'][a]<0 and r['locks']['base']>=0 for r in xs),changes_of_whole=sum(r['locks'][a]>=0 and r['locks']['base']>=0 and r['locks'][a]!=r['locks']['base'] for r in xs));return p
def detail(rows):
 n=len(rows);ww=[val(r,e['decision'])-val(r,e['mask']) for r,e in rows]
 return dict(**diffbody(ww),changed=sum(e['decision']!=e['mask'] for r,e in rows),new_adopt=sum(e['mask']<0 and e['decision']>=0 for r,e in rows),prior=float(np.mean([e['prior'][e['s']] for r,e in rows])) if n else None,post=float(np.mean([e['v'][e['s']] for r,e in rows])) if n else None,future=float(np.mean([val(r,e['s']) for r,e in rows])) if n else None,first_neg_still_nonpositive=sum(e['prior'][e['s']]<e['v'][e['s']]<=0 for r,e in rows),benefit_sum=sum(val(r,e['decision'])-val(r,e['old']) for r,e in rows),bid_mean=float(np.mean([e['bid'] for r,e in rows])) if n else None)
def inquiry(xs,group):
 rr=[(r,e) for r in xs for e in r['events'] if e['group']==group];neutral=[a for a in rr if a[1]['terminal']==0];cross=[a for a in neutral if a[1]['mask']<0 and a[1]['decision']>=0];dd=dict(all=detail(rr),zero=detail(neutral),neutral_new_adopt=detail(cross),receipts={s:detail([t for t in rr if t[1]['receipt']==j]) for j,s in enumerate(SYM)})
 if group in ('optional','random'):
  dd.update(retested_same=sum(e['s']==next(x['s'] for x in r['events'] if x['group']=='common') for r,e in rr),after_zero_first=sum(next(x['terminal'] for x in r['events'] if x['group']=='common')==0 for r,e in rr),example={})
  for lab,sgn in [('helped',1),('harmed',-1)]:
   for r,e in rr:
    if (val(r,e['decision'])-val(r,e['mask']))*sgn>0:
     dd['example'][lab]={k:r[k] for k in ('i','k','w','u','tar','inc','Y16')};dd['example'][lab].update(first=next(a for a in r['events'] if a['group']=='common'),second=e);break
 return dd
def report(o):
 hd=read(o/'start.json');audit=read(o/'audit.json');fit=read(F/('wire_fit' if hd['wire'] else 'fit1')/'exit.json');s=F/('wire_practice' if hd['wire'] else 'practice1');practice=read(s/'exit.json');xx=[]
 for w in audit['workers']:
  p=o/'stored'/f"{w['i']}.json.gz";assert sha(p)==w['shard']
  with gzip.open(p,'rt',encoding='utf8') as f:xx.extend(json.load(f))
 pc=Counter();ct=Counter();used=Counter();p0=Counter()
 for a in audit['workers']:pc.update(a['physical']);ct.update(a['counts']);used.update(a['cost'])
 for a in practice['workers']:p0.update(a['counts'])
 data=dict(blind={'counts':dict(ct),'physical':dict(pc),'common':dict(used)},practice=dict(wall=practice['wall'],counts=dict(p0),panels=[a['panels'] for a in practice['workers']]),fit=fit,by={});txt=['# V418｜打平以后，要不要花一次实践再判断？','','每个改法都在本地模拟环境实际执行。效用是同一扰动下相对原操作的终局效用差，不是胜率。两条对照设计使用同一批新首局，不将它们合并算独立样本。','',f"练习 {p0['ordinary']:,} 个普通首局，{p0['eligible']:,} 个可调查失败；按案例执行 {p0['practice_wholes']:,} 次完整候选试验、{p0['future_wholes']:,} 次独立扰动的完整候选考察。采集 {practice['wall']/60:.2f} 分钟；随后拟合、面板验证、交叉拟合的试验价值校准共 {fit['wall']/60:.2f} 分钟。训练池/整板留出案例 {fit['actual_root_train']:,}/{fit['valid']:,}，两折响应分布与一个 {fit['critic_dim']} 系数的报价模型。",'',f"新盲测 {ct['ordinary']:,} 个普通首局、{ct['eligible']:,} 个可调查失败，全部行动在 16 次后续扰动之前封存。共 {pc['episodes']:,} 个模拟回合、{pc['steps']:,} 个环境步，包含共享参照/三次共同诊断/后续考察，不是独立训练次数。"]
 for inc,group in [(0,'open'),(1,'supported')]:
  xs=[r for r in xx if r['inc']==inc];aa=['base']+([] if inc else SN)+CN;metrics={a:arm(xs,a) for a in aa};pairs=[('optional','stop'),('optional','optional_mask'),('optional','random'),('optional','optional_mean'),('stop','stop_mean')]+([] if inc else [('new','old'),('new','fresh'),('new','new_mask'),('new','new_mean'),('new','fill'),('old_net','old'),('new_mean','old')]);comp={a+'-'+b:contrast(xs,a,b) for a,b in pairs};det={a:inquiry(xs,a) for a in (['common','optional','random'] if inc else ['new','common','optional','random'])};data['by'][group]=dict(n=len(xs),metrics=metrics,comp=comp,detail=det);txt+=['','## '+('原先已有暂定改法' if inc else '原先尚未决定改法')+f'：{len(xs):,} 案','','|方案|相对原决定的效用变化/案|更好/更差（其余持平）|追加完整试验|第二次/同案|追加环境步/案|','|---|---:|---:|---:|---:|---:|']
  for a,m in metrics.items():txt.append(f"|{LABEL[a]}|{m['avg']:+.6f}|{m['better']}/{m['worse']}|{m['tickets']:,}|{m['second']:,}|{m['steps_per_case']:.2f}|")
  txt+=['','|配对比较|效用差/案|选择不同|效果更好/更差|来源正/负/零|前后各8个扰动的效用差/案|','|---|---:|---:|---:|---:|---|']
  for (a,b),p in zip(pairs,comp.values()):
   ss=np.array(list(p['sources'].values()));txt.append(f"|{LABEL[a]} vs {LABEL[b]}|{p['avg']:+.6f}|{p['changed']}|{p['better']}/{p['worse']}|{(ss>0).sum()}/{(ss<0).sum()}/{(ss==0).sum()}|{p['halves'][0]:+.6f} / {p['halves'][1]:+.6f}|")
  for a in ('common','optional'):
   z=det[a];ne=z['neutral_new_adopt'];l=z['zero'];txt.append(f"\n{LABEL['stop' if a=='common' else a]}的当前试验：{l['n']:,} 次实测终局打平；其中揭示回执后从原操作改为采纳 {ne['n']} 次（比不读更好/差/平 {ne['better']}/{ne['worse']}/{ne['tie']}，效用差总和 {ne['total']:+.4f}）。另有 {l['first_neg_still_nonpositive']} 次虽提高了对所试方案的预估，却依然没有把其预估推过原操作零线。")
  opt=det['optional'];txt.append(f"\n自选复试 {opt['all']['n']} 次，同一方案再试 {opt['retested_same']}，换试另一完整方案 {opt['all']['n']-opt['retested_same']}；{opt['after_zero_first']} 次发生于第一张追加回执打平之后。")
 txt+=['','## 范围','新模型推断的是候选在这些任务中的反应与实践价值，不是隐藏病因或任意开放式发明。票数上限相同不保证实际环境步相同；动作不同也不保证未来一定不同。读/不读对照仅隔离当前回执，不能把整条分票轨迹的收益都归功于反馈内容。收益小或来源分歧时不作一般优越性结论。练习回执和评价回合不充作独立种子。']
 dump(o/'metrics.json',data);(o/'RESULTS.md').write_text('\n'.join(txt)+'\n',encoding='utf8');print([(k,g['n'],g['comp']['optional-stop']['avg']) for k,g in data['by'].items()])
if __name__=='__main__':report(F/sys.argv[1])

