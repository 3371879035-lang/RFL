"""Analysis of the sealed decisions vs independent later practice. No training, simulation or parameter selection."""
from pathlib import Path
import json,gzip,csv,hashlib
import numpy as np
P=Path(__file__).resolve().parent
NAMES={'masked':'V429：同路线，遮住中途读数','trusted':'V430：读数直接进入留用值','random':'同路线，公开随机选读数','direction':'历史总体倾向，不区分情境','now':'按当前情境当场决定，不复试','optional':'V431：可自选再试，再决定','simple_yoked':'同路同复试，直接按复试正负反应','ordinary':'普通补练，固定两次都练目标','ordinary_yoked':'普通补练，获得相同复试清单','always':'所有建议冲突都再实试一次'}
def rd(p):return json.loads(p.read_bytes())
def hh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def writej(n,v):
 with (P/n).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,allow_nan=False,indent=2)
def writet(n,s):
 with (P/n).open('x',encoding='utf8') as f:f.write(s)
def mean(x):return float(np.mean(x)) if len(x) else None
def signed(a,mask):return dict(better=int(sum(mask&(a>0))),worse=int(sum(mask&(a<0))),equal=int(sum(mask&(a==0))))
def evaluate(rows):
 if not rows:return dict(n=0)
 first=np.array([[h[0] for h in r['halves']] for r in rows],int);yy=first.sum(1)/32;src=np.array([r['i'] for r in rows]);wins=np.array([r['w'] for r in rows]);roots=np.array([r['root'] for r in rows]);_,iv,nv=np.unique(roots,return_inverse=True,return_counts=True);T=[r['ticket431'] for r in rows];F=[r['final431'] for r in rows];A={k:np.array([v[k] for v in F],int) for k in NAMES};b=A['masked'];c=A['trusted'];conf=b!=c;request=np.array([t['request'] for t in T]);z=np.array([r['net10'] if r['net10'] is not None else 99 for r in rows]);cost=np.array([r['cost10'] for r in rows]);ad=[r['route']['adaptive'] for r in rows];p8=np.array([r['cost8'][i]+r['cost9'] for i,r in zip(ad,rows)]);ordinary=np.array([r['cost8'][0]+r['cost9'] for r in rows]);n=len(rows);allrows=np.ones(n,bool);algs={}
 def compare(a,b):
  ch=a-b;d=ch*yy;loo=[mean(d[src!=i]) for i in np.unique(src) if np.any(src!=i)];hh=first*ch[:,None];m=ch!=0
  return dict(mean=mean(d),root_equal=float(np.average(d,weights=1/nv[iv])),sum_32=int(hh.sum()),two_batches=(hh.mean(0)/16).tolist(),difference=int(sum(m)),better_worse_equal=signed(d,m),both_batches_for=int(np.sum(np.all(hh>0,axis=1))),both_against=int(np.sum(np.all(hh<0,axis=1))),first_second_windows=[mean(d[wins<32]),mean(d[wins>=32])],loo=[min(loo),max(loo)] if loo else None,by_source={str(i):[int(sum(src==i)),int(hh[src==i].sum())] for i in np.unique(src)})
 for nm,a in A.items():
  m=conf if nm=='always' else request if nm in ('optional','simple_yoked','ordinary_yoked') else allrows&False;pp=ordinary if nm.startswith('ordinary') else p8
  algs[nm]=dict(kept=int(a.sum()),retests=int(m.sum()),practice_sessions=2*n+int(m.sum()),practice_steps=int(pp.sum()+cost[m].sum()),third_steps=int(cost[m].sum()),utility=mean(a*yy),two_batches=(first*a[:,None]).mean(0).__truediv__(16).tolist())
 def take(k,m):
  fil=conf&m;s=c-b;ret=request&fil;now=A['now'];opt=A['optional'];gw=(A['always']-now)*yy;d=opt-now
  ev=np.array([t.get('expected_extra',0.) for t in T]);tabv=np.array([len(set(t['table']))>1 for t in T]);zero=np.array([t['table'][2] for t in T]);haver=np.where(request,zero,now);sg=(opt-b)*yy
  return dict(n=int(fil.sum()),roots=len(np.unique(roots[fil])),suggest_adopt=int(sum(fil&(s==1))),suggest_drop=int(sum(fil&(s==-1))),accept_now=int(sum(fil&(now==c))),accept_final=int(sum(fil&(opt==c))),accept_vs_mask=signed(sg,fil&(opt!=b)),requests=int(ret.sum()),mean_predicted_gain=mean(ev[fil]),mean_real_gain_of_always_testing=mean(gw[fil]),predicted_positive=int(sum(fil&(ev>0))),different_tables=int(sum(fil&tabv)),all_possible_tables=dict(__import__('collections').Counter(''.join(map(str,t['table'])) for t,m in zip(T,fil) if m)),tested_oracle_score_histogram=[int(sum(fil&(z==j))) for j in range(-2,3)],requested_score_histogram=[int(sum(ret&(z==j))) for j in range(-2,3)],actually_changed_after_test=int(sum(fil&(d!=0))),changes_after_test=signed(d*yy,fil&(d!=0)),request_changed_with_zero=int(sum(ret&(z==0)&(d!=0))),request_changed_with_nonzero=int(sum(ret&(z!=0)&(d!=0))),actual_differs_from_substituting_zero=int(sum(ret&(opt!=haver))),held_sum_for_actual_minus_zero_substitute=int(np.sum((opt-haver)[fil]*first[fil].sum(1))),real_vs_ordinary_sum=int(np.sum((opt-A['ordinary_yoked'])[fil]*first[fil].sum(1))),held_ties=int(sum(fil&(yy==0))))
 # Post-design, read-only diagnostic. Same channel/lag as sealed at t8, never supplied as t10 feedback to acting policies.
 def trail(mask):
  v=[r['unused10'] for r,ok in zip(rows,mask) if ok]
  return dict(n=len(v),rule_actually_changed_action=sum(el['fired'] for el in v),endpoint_changed=sum(el['endpoint_changed'] for el in v),any_aligned_public_change=sum(el['any_public_change'] for el in v),earlier_question_low_same_high_missing=[sum(el['old_question_event']==j for el in v) for j in range(4)],earlier_question_on_same_target=sum(el['same_question_route'] for el in v))
 rawtrail={k:trail(m) for k,m in [('all_paid',conf),('requested',request),('requested_net_zero',request&(z==0)),('all_paid_net_zero',conf&(z==0))]}
 rawtrail['requests_relying_only_on_extreme_scores']=sum(t['request'] and len(set(t['table'][1:4]))==1 for t in T)
 rawtrail['requests_no_decision_variation_on_actual_original_ref_net_support']=sum(r['ticket431']['request'] and len({r['ticket431']['table'][v+2] for v in r['unused10']['algebraic_net_support_after_original_and_ref']})==1 for r in rows)
 direct=rd(P/'fit'/'model.json')['direction'];audit_gain={}
 for name,cond in [('conflicts',conf),('ask',request),('no_ask',conf&~request)]:
  if not any(cond):audit_gain[name]={'n':0};continue
  tt=[t for t,k in zip(T,cond) if k];sign=(c-b)[cond];actual=first[cond]*sign[:,None]/16;im=np.array([t['g0'] for t in tt]);po=np.array([t['g10'][int(v)+2] for t,v in zip(tt,z[cond])]);glob=np.array([direct[str(j)] for j in sign]);obs=actual.mean(1)
  audit_gain[name]=dict(n=int(sum(cond)),measured_G=mean(obs),measured_G_when_model_favours_flip=mean(obs[im>0]),measured_G_if_model_declines_flip=mean(obs[im<=0]),heads={k:dict(mean_prediction=mean(v),mse_by_batch=((v[:,None]-actual)**2).mean(0).tolist(),mse_to_pooled=float(np.mean((v-obs)**2))) for k,v in [('direction',glob),('now',im),('after',po),('predict_zero',np.zeros(len(im)))]})
 rawtrail['signed_forecasts_vs_locked_outcomes']=audit_gain
 pairs={}
 for x,y in [('optional',k) for k in NAMES if k!='optional']+[('now','masked'),('now','trusted'),('now','direction'),('direction','masked'),('trusted','masked'),('always','now'),('always','optional')]:
  pairs[x+'-'+y]=compare(A[x],A[y])
 stats={}
 for tag,ms in [('all',allrows),('request',request),('decline',~request),('add',c>b),('withdraw',c<b)]:stats[tag]=take(tag,ms)
 # Consequence beliefs retained independently of the later action. Prediction target is future paired sign, not a cause label.
 base=np.array([r['fork'][str(d)]['r9']['full'] for r,d in zip(rows,ad)]);k=np.where(first>0,0,np.where(first<0,1,2));ix=np.arange(n)[:,None];beliefs={}
 for method in ('choice','random'):
  po=np.array([r['process430'][str(d)][method]['p'] for r,d in zip(rows,ad)]);dlog=np.log(po[ix,k]/base[ix,k]);beliefs[method]=dict(log_gain_batches=dlog.mean(0).tolist(),max_class_changed=int(sum(po.argmax(1)!=base.argmax(1))),mean_abs_shift=mean(np.abs(po-base).sum(1)/2))
 return dict(n=n,roots=len(np.unique(roots)),strata_by_source={str(i):int(sum(src==i)) for i in np.unique(src)},held_sign_counts=[int(sum(yy>0)),int(sum(yy<0)),int(sum(yy==0))],algorithms=algs,compare=pairs,conflicts=stats,belief=beliefs,stored_only_unused_retest_process=rawtrail,retention_flip_rate_eligible=float(conf.mean()))
def main():
 o=P/'blind1';a=rd(o/'audit.json');ex=rd(o/'exit.json');assert a['complete'] and a['native']==hh(o/'exit.json') and a['code']==hh(P/'audit431.py');h=rd(P/'fit'/'model.json');sup=rd(P/'fit'/'support.json');assert sup['model_sha']==hh(P/'fit'/'model.json')
 rs=[]
 for i in range(8):
  f=o/f'verified_{i}.json.gz';assert hh(f)==a['workers'][i]['sha']
  with gzip.open(f,'rt',encoding='utf8') as g:rs+=json.load(g)
 T=[r for r in rs if r['tie'] and r['stratum']==1];S=[r for r in rs if r['tie'] and r['stratum']==2];p=evaluate(T);s=evaluate(S)
 def allcases(u):
  sel=[r for r in rs if r['stratum']==u];return dict(n=len(sel),non_double=sum(not r['tie'] for r in sel),all_optional_minus_ordinary_yoked=mean([(r['final431']['optional']-r['final431']['ordinary_yoked'] if r['tie'] else r['before']['old']-r['before']['ordinary'])*sum(h[0] for h in r['halves'])/32 for r in sel]))
 assert len(T)+len(S)==a['counts']['paired_extra']; assert p['algorithms']['always']['third_steps']+s['algorithms']['always']['third_steps']==a['bill'].get('t10',0)
 writej('result.json',dict(complete=True,primary=p,secondary=s,all_disputes=allcases(1),all_sampled_agreements=allcases(2),archive={'D':h['archive_D'],'C':h['archive_C'],'oof':sup},counts=a['counts'],physical=a['physical'],bill=a['bill'],native_wall=ex['wall'],inputs={str(f.name):hh(f) for f in [o/'audit.json',o/'exit.json',P/'fit'/'model.json',P/'PROTOCOL.md',P/'results431.py']}))
 with (P/'primary_cases.tsv').open('x',encoding='utf8',newline='') as f:
  w=csv.writer(f,delimiter='\t');names=list(NAMES);w.writerow(['source','window','track','case','numeric_root','goal','route','chosen_lag','channel','event_0down_1same_2up_3missing','hyp_good_P_seen','hyp_bad_P_seen','hyp_tied_P_seen','reward8','reward9','old_P_good','new_P_good','proposal_gain_now','expected_retest_gain','plan_if_minus2_to_plus2','requested','actual_extra_if_always','retest_steps_if_always',*names,'held_a_sum16','held_b_sum16'])
  for r in T:
   u=r['ticket431'];d=r['route']['adaptive'];st=str(d);f0=r['details430'][st]['choice'];m=f0['seen']['event'];w.writerow([r['i'],r['w'],r['k'],r['u'],r['root'],r['g'],d,f0['j']//8+1,f0['j']%8+1,m,*[v[m] for v in f0['base_forecast']],r['observed8'][d]//16-2,r['observed9']//16-2,r['fork'][st]['r9']['full'][0],r['process430'][st]['choice']['p'][0],u.get('g0'),u.get('expected_extra'),''.join(map(str,u['table'])),int(u['request']),r['net10'],r['cost10'],*[r['final431'][k] for k in names],*[h[0] for h in r['halves']]])
 def effect(r,a,b):return (r['final431'][a]-r['final431'][b])*sum(h[0] for h in r['halves'])
 cases=[];used=set()
 for label,condition in [('实试改变决定，两批合计更好',lambda r:effect(r,'optional','now')>0),('实试改变决定，两批合计更差',lambda r:effect(r,'optional','now')<0),('实试改变决定，但未测出净差',lambda r:r['final431']['optional']!=r['final431']['now'] and effect(r,'optional','now')==0),('复试回报与假定持平不同，而且影响决定',lambda r:r['ticket431']['request'] and r['final431']['optional']!=r['ticket431']['table'][2]),('申请复试，得到持平，行动未变',lambda r:r['ticket431']['request'] and r['net10']==0 and r['final431']['optional']==r['final431']['now']),('未申请；必试对照事后更好',lambda r:not r['ticket431']['request'] and effect(r,'always','optional')>0),('保留过程线索但不照办，两批合计更好',lambda r:r['ticket431']['eligible'] and effect(r,'optional','trusted')>0),('照办过程建议，两批合计更差',lambda r:r['ticket431']['eligible'] and effect(r,'optional','masked')<0),('建议分歧，未由此定因',lambda r:r['ticket431']['eligible'])]:
  v=next((x for x in T if x['root'] not in used and condition(x)),None)
  if v is not None:used.add(v['root']);cases.append((label,v))
 cl=['# V431｜看法、事先应对表、所见反馈与后果','同一类只展示按来源及采集顺序遇到的第一个未展示案例，不代表频率。0=保留原法；1=留用目标整套。所有主组在逐案表中。','']
 for label,r in cases:
  u=r['ticket431'];d=str(r['route']['adaptive']);j=r['details430'][d]['choice'];m=j['seen']['event'];a0=r['final431'];ev=['低','相同','高','缺读'][m];names3=['有益','有害','持平'];cl+=['## '+label,f"来源{r['i']} / 窗口{r['w']} / {r['k']} / {r['u']}（根 {r['root']}）。在实试前选择动作改变后第{j['j']//8+1}步、通道{j['j']%8+1}；实际观察为「{ev}」。在三个假说下，这一观测的事前概率依次为 "+'、'.join(names3[i]+f" {100*v[m]:.1f}%" for i,v in enumerate(j['base_forecast']))+'。',f"看过程读数前后对目标有益的概率 {r['fork'][d]['r9']['full'][0]:.3f} → {r['process430'][d]['choice']['p'][0]:.3f}；原决定 {u['b']}，过程建议 {u['c']}，当前实践价值头选 {u['now']}。封存的复试应对表按净分 −2/−1/0/+1/+2 为 {u['table']}；请求={u['request']}，"+('模型实际得到的复试净分' if u['request'] else '仅必试对照可见的复试净分')+f" {r['net10']}。最终可选复试法 {a0['optional']}，同机会普通法 {a0['ordinary_yoked']}。锁定后目标相对原法的两批净分合计分别为 {r['halves'][0][0]:+d}、{r['halves'][1][0]:+d}（每批16次）；不是原因标签。",'']
 writet('CASE.md','\n'.join(cl)+'\n')
 print('primary',p['n'],p['algorithms'],p['conflicts']['all'],'secondary',s['n'],flush=True)
if __name__=='__main__':main()
