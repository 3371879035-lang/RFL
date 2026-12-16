"""Stored only. Compare beliefs on independent future process signatures, and decisions on future realised net effects."""
from pathlib import Path
import numpy as np,json,gzip,csv,hashlib
from collections import Counter
P=Path(__file__).resolve().parent
NAMES={'masked':'同模型，只看复试净分','choice':'净分＋自选过程读数','random':'净分＋随机过程读数','reuse':'净分＋沿用上次问题','ordinary3':'普通补练：三次均练目标','old429':'V429：不加这次复试','old431':'V431：按自己的申请复试'}
def rd(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(n,obj):
 with (P/n).open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def avg(a):return float(np.mean(a)) if len(a) else None
def stats(v):
 return [float(k) for k in np.quantile(v,[0,.5,1])] if len(v) else None
def prob(p,h):return np.where(h==1,p,1-p)
def contrast(a,b,Y,roots,src):
 n=len(a);d=a-b;y=Y.mean(1);m=d!=0;dd=d*y;pv=d[:,None]*Y;_,ix,count=np.unique(roots,return_inverse=True,return_counts=True);ls=[avg(dd[src!=i]) for i in np.unique(src) if np.any(src!=i)]
 return dict(mean=avg(dd),root_equal=float(np.average(dd,weights=1/count[ix])),halves=pv.mean(0).tolist(),source_leave_one_range=[min(ls),max(ls)] if ls else None,different=int(sum(m)),added=int(sum(d==1)),withdrawn=int(sum(d==-1)),better=int(sum(dd>0)),worse=int(sum(dd<0)),unchanged_outcome_despite_changed_action=int(sum(m&(dd==0))),both_halves_better=int(np.all(pv>0,axis=1).sum()),both_halves_worse=int(np.all(pv<0,axis=1).sum()),net_units_across_32=int(round(dd.sum()*32)),by_source={str(i):[int(sum(src==i)),avg(dd[src==i])] for i in np.unique(src)})
def rowview(r):
 card=r['plan432'];n=r['net10'];z=n+2;H=np.array(r['held_modes432']['16']);H5=r['held_modes432']['5'];V=r['final432'];p0=card['p1_by_z'][z];base=card['net_only_value'][z];gap=card['value_per_belief_unit'][z];rec={}
 for nm,v in card['views'].items():
  read=r['witness432'][nm];m=read['event'];j=v['j'];L=np.asarray(v['by_z_h'][z]);tp=np.asarray(v['by_h_before']);post=v['p1'][z][m];pL=tp[:,:3]/tp[:,:3].sum(1,keepdims=True);pZ=L[:,:3]/L[:,:3].sum(1,keepdims=True)
  rec[nm]=dict(j=j,m=m,seen=read,post=post,v=v['value'][z][m],A=V[nm],raw_pre_probs=tp.tolist(),pre_by_H_actual=tp[:,m].tolist(),post_by_H_actual=L[:,m].tolist(),pre_direction_modes=pL.argmax(1).tolist(),pre_separation=float(np.abs(pL[0]-pL[1]).sum()/2),conditional_separation=float(np.abs(pZ[0]-pZ[1]).sum()/2),menus=v['action'][z],menu_probability=v['p1'][z],gain_if_true_H=(np.log(prob(post,H))-np.log(prob(p0,H))).tolist())
 return dict(i=r['i'],w=r['w'],k=r['k'],u=r['u'],root=r['root'],prior_dispute=r['stratum']==1,goal=r['g'],route=r['route']['adaptive'],net=n,old_request=r['ticket431']['request'],conflict431=r['ticket431']['eligible'],k_classes=H.tolist(),k5=H5,offchannel=r['held_offchannel432'],later=[h[0]/16 for h in r['halves']],known_before=card['joint_z_h'],prior=p0,base=base,bridge_gap=gap,views=rec,actions={**V,'old429':r['final431']['masked'],'old431':r['final431']['optional']},samepath_cost=r['cost8'][r['route']['adaptive']]+r['cost9']+r['cost10'],ordinary_cost=r['cost8'][0]+r['cost9']+r['cost10'],cost10=r['cost10'])
def evaluate(rs):
 if not rs:return dict(n=0)
 n=len(rs);Y=np.array([r['later'] for r in rs]);y=Y.mean(1);H=np.array([r['k_classes'] for r in rs]);H5=np.array([r['k5'] for r in rs]);pr=np.array([r['prior'] for r in rs]);v0=np.array([r['base'] for r in rs]);gap=np.array([r['bridge_gap'] for r in rs]);src=np.array([r['i'] for r in rs]);roots=np.array([r['root'] for r in rs]);px=np.array([r['samepath_cost'] for r in rs]);ex=np.array([r['cost10'] for r in rs]);oc=np.array([r['ordinary_cost'] for r in rs]);req=np.array([r['old_request'] for r in rs],bool)
 A={nm:np.array([r['actions'][nm] for r in rs],int) for nm in NAMES};costs={nm:(oc if nm=='ordinary3' else px-ex if nm=='old429' else px-ex+ex*req if nm=='old431' else px) for nm in NAMES};first=Y*16;arms={nm:dict(kept=int(sum(a)),third_trials=0 if nm=='old429' else int(req.sum()) if nm=='old431' else n,steps=int(costs[nm].sum()),utility=avg(y*a),utility_halves=(Y*a[:,None]).mean(0).tolist()) for nm,a in A.items()}
 assert np.array_equal(costs['masked'],costs['choice']) and np.array_equal(costs['random'],costs['choice']) and np.array_equal(costs['reuse'],costs['masked'])
 comparisons={nm:contrast(A['choice'],a,Y,roots,src) for nm,a in A.items() if nm!='choice'};compares_base={nm:contrast(A['masked'],a,Y,roots,src) for nm,a in A.items() if nm in ('ordinary3','old429','old431')};belief={};logs={}
 for nm in ('choice','random','reuse'):
  RR=[r['views'][nm] for r in rs];p=np.array([a['post'] for a in RR]);j=np.array([a['j'] for a in RR]);m=np.array([a['m'] for a in RR]);lg=np.log(prob(p[:,None],H)/prob(pr[:,None],H));lg5=np.log(prob(p[:,None],H5)/prob(pr[:,None],H5));brier=(pr[:,None]-H)**2-(p[:,None]-H)**2;vis=m!=3;d=p-pr;logs[nm]=lg;ln=lg.mean(1);ll=[avg(ln[src!=i]) for i in np.unique(src) if np.any(src!=i)];mv=(p>.5)!=(pr>.5);da=A[nm]!=A['masked'];menus=np.array([v['menus'] for v in RR]);pv=np.array([v['v'] for v in RR]);pp=np.array([v['pre_direction_modes'] for v in RR]);pst=(v0[:,None]-Y)**2-(pv[:,None]-Y)**2
  label_b=np.array([avg(lg[H==h]) if np.any(H==h) else 0 for h in (0,1)])
  belief[nm]=dict(field_counts=np.bincount(j,minlength=24).tolist(),events=np.bincount(m,minlength=4).tolist(),readable=int(vis.sum()),mean_H1_before=avg(pr),mean_H1_after=avg(p),mean_abs_change=avg(np.abs(d)),largest_abs_change=float(np.max(abs(d))),probability_differs=int(np.sum(np.abs(d)>1e-12)),no_read_changes=int(np.sum((~vis)&(d!=0))),modal_H_flips=int(mv.sum()),modal_count_improved_by_half=np.sum((p[:,None]>.5)==H,0).astype(int).tolist(),base_modal_correct_by_half=np.sum((pr[:,None]>.5)==H,0).astype(int).tolist(),log_gain_by_half=lg.mean(0).tolist(),log_gain_matched_five=lg5.mean(0).tolist(),log_gain_by_type=label_b.tolist(),joint_types_have_cases=all(np.any(H==h) for h in (0,1)),brier_improvement_by_half=brier.mean(0).tolist(),leave_one_source_log=[min(ll),max(ll)] if ll else None,log_by_source={str(i):avg(ln[src==i]) for i in np.unique(src)},log_gain_if_readable=avg(ln[vis]),prior_directional_modes_differ=int(np.sum(pp[:,0]!=pp[:,1])),pre_measured_rival_separation=avg([v['pre_separation'] for v in RR]),t10_action_table_can_differ_on_directions=int(sum(np.any(menus[:,:3]!=menus[:,:1],axis=1))),actually_changed_action=int(da.sum()),value_mse_improvement_by_half=pst.mean(0).tolist())
  preobs=np.array([a['pre_by_H_actual'] for a in RR]);preprior=np.array([np.array(r['known_before'])[:,1].sum() for r in rs]);pooled=preobs[:,0]*(1-preprior)+preobs[:,1]*preprior;im=np.arange(n)[:,None]
  belief[nm]['pretest_log_likelihood_gain_by_later_type']=np.log(preobs[im,H]/pooled[:,None]).mean(0).tolist()
  belief[nm]['future_type_given_pretest_process_sep']=dict(points=n,prior_mixture_event_nll=avg(-np.log(pooled)),conditional_event_nll_by_half=(-np.log(preobs[im,H])).mean(0).tolist())
  if nm=='choice':
   hminus=np.array([r['offchannel'] for r in rs]);belief[nm]['off_asked_channel_sensitivity']=dict(label_same_as_full_by_half=(hminus==H).mean(0).tolist(),later_A_B_agreement=avg(hminus[:,0]==hminus[:,1]),log_gain_by_half=np.log(prob(p[:,None],hminus)/prob(pr[:,None],hminus)).mean(0).tolist())
 # Cross halves: reveal only one half's repeatable type, judge proposed decision on the OTHER half's return. Not a deployable policy or oracle optimum.
 cross=[]
 for j in (0,1):
  trueh=H[:,j];y2=Y[:,1-j];res=y2-v0;known=v0+(trueh-pr)*gap;ac=(known>0).astype(int);delta=(ac-A['masked'])*y2
  cross.append(dict(type_half=j+1,pay_half=2-j,action_delta=avg(delta),action_changes=int(np.sum(ac!=A['masked'])),better=int(sum(delta>0)),worse=int(sum(delta<0)),mse_improvement=avg((v0-y2)**2-(known-y2)**2),future_mean_by_type=[avg(y2[trueh==k]) for k in (0,1)],residual_by_type=[avg(res[trueh==k]) for k in (0,1)]))
 co=np.zeros((2,2),dtype=int);np.add.at(co,(H[:,0],H[:,1]),1);expagree=float((co.sum(0)*co.sum(1)).sum()/n**2);obsagree=float(np.trace(co)/n)
 return dict(n=n,roots=len(np.unique(roots)),eligible431=int(sum(r['conflict431'] for r in rs)),requested431=int(req.sum()),zero_score=int(sum(r['net']==0 for r in rs)),held_type_halves=co.tolist(),repeat_agreement=obsagree,chance_agreement=expagree,repeat_kappa=(obsagree-expagree)/(1-expagree) if expagree<1 else None,observed_Y_signs=[int(sum(y<0)),int(sum(y==0)),int(sum(y>0))],arms=arms,choice_minus=comparisons,masked_minus=compares_base,belief=belief,choice_minus_random_log=(logs['choice']-logs['random']).mean(0).tolist(),choice_minus_reuse_log=(logs['choice']-logs['reuse']).mean(0).tolist(),same_field_random=sum(r['views']['choice']['j']==r['views']['random']['j'] for r in rs),same_field_reuse=sum(r['views']['choice']['j']==r['views']['reuse']['j'] for r in rs),absolute_base_margin=stats(abs(v0)),bridge_gap_range=stats(gap),hypothetical_cross_half_type=cross)
def main():
 o=P/'blind2';au=rd(o/'audit.json');ex=rd(o/'exit.json');assert au['complete'] and au['native']==sha(o/'exit.json') and au['code']==sha(P/'audit432.py');rr=[]
 for i in range(8):
  f=o/f'verified_{i}.json.gz';assert sha(f)==au['workers'][i]['sha']
  with gzip.open(f,'rt',encoding='utf8') as h:rr+=json.load(h)
 ties=[rowview(r) for r in rr if r['tie']];main=[r for r in ties if r['prior_dispute']];side=[r for r in ties if not r['prior_dispute']];p=evaluate(main);s=evaluate(side);assert p['n']+s['n']==au['counts']['paired_extra'] and sum(r['cost10'] for r in ties)==au['bill']['t10']
 groups={'main':p,'secondary':s,'main_zero':evaluate([r for r in main if r['net']==0]),'main_nonzero':evaluate([r for r in main if r['net']!=0]),'main_old_request':evaluate([r for r in main if r['old_request']]),'main_old_conflict':evaluate([r for r in main if r['conflict431']])}
 def overall(st):
  org=[r for r in rr if r['stratum']==st];tot=0.;amt=0.
  for r in org:
   if r['tie']:act=r['final432']['choice'];other=r['final432']['ordinary3'];mask=r['final432']['masked']
   else:act=mask=r['before']['old'];other=r['before']['ordinary']
   Y=sum(z[0] for z in r['halves'])/32;tot+=(act-other)*Y;amt+=(act-mask)*Y
  return dict(n=len(org),non_double=sum(not r['tie'] for r in org),choice_minus_ordinary=tot/len(org),choice_minus_mask=amt/len(org))
 fit=rd(P/'fit'/'model.json');pt=rd(P/'data'/'prototypes.json');cs=np.array(pt['centres']);rank=np.argsort(-abs(cs[1]-cs[0]))[:6];proto=[dict(lag=int((j%24)//8+1),channel=int(j%8+1),direction='低' if j<24 else '高',frequency=cs[:,j].tolist()) for j in rank]
 save('result.json',dict(complete=True,study='V432',groups=groups,all_original_disputes=overall(1),all_sampled_agreements=overall(2),counts=au['counts'],physical=au['physical'],bill=au['bill'],wall_seconds=ex['wall'],new_cpu_for_precommit_seconds=au['new_forecast_cpu'],training={k:fit[k] for k in ('train_roots','train_rows','train_primary_roots','epochs','net_parameters','temperature','seconds','diagnostics')},learned_prototype_contrast=proto,proto_counts=pt['counts'],source_hashes={str(f.relative_to(P)):sha(f) for f in (P/'PROTOCOL.md',P/'MODEL.md',P/'results432.py',P/'fit'/'model.json',o/'audit.json',o/'exit.json')}))
 with (P/'primary_cases.tsv').open('x',encoding='utf-8',newline='') as f:
  wr=csv.writer(f,delimiter='\t');wr.writerow(['source','window','track','case','root','net10','lag','channel','event_low_same_high_missing','pre_prob_actual_H0','pre_prob_actual_H1','prior_H1_given_net','after_H1','gain_per_belief_unit','value_mask','value_read','future_type_A','future_type_B','future_A_sum16','future_B_sum16','same_route_steps','ordinary_steps',*NAMES])
  for r in main:
   v=r['views']['choice'];j=v['j'];wr.writerow([r['i'],r['w'],r['k'],r['u'],r['root'],r['net'],j//8+1,j%8+1,v['m'],*v['pre_by_H_actual'],r['prior'],v['post'],r['bridge_gap'],r['base'],v['v'],*r['k_classes'],*[int(16*y) for y in r['later']],r['samepath_cost'],r['ordinary_cost'],*[r['actions'][k] for k in NAMES]])
 cases={};used=set()
 def picked(n,fil):
  z=next((r for r in main if r['root'] not in used and fil(r)),None)
  if z:used.add(z['root']);cases[n]=z
 def du(r):return (r['actions']['choice']-r['actions']['masked'])*sum(r['later'])
 picked('打平时过程读数改好决定',lambda r:r['net']==0 and du(r)>0);picked('打平时过程读数改坏决定',lambda r:r['net']==0 and du(r)<0);picked('过程推动判断，两批都支持且不改行动',lambda r:r['net']==0 and r['prior']>.5 and r['views']['choice']['post']<.5 and r['k_classes']==[0,0] and r['actions']['choice']==r['actions']['masked'] or r['net']==0 and r['prior']<.5 and r['views']['choice']['post']>.5 and r['k_classes']==[1,1] and r['actions']['choice']==r['actions']['masked']);picked('看法翻转，后续两批都不支持',lambda r:(r['prior']>.5)!=(r['views']['choice']['post']>.5) and all(int(r['views']['choice']['post']>.5)!=h for h in r['k_classes']));picked('改了决定，后来实测净差为零',lambda r:r['actions']['choice']!=r['actions']['masked'] and du(r)==0);picked('读数缺失，没有借口改变原判断',lambda r:r['views']['choice']['m']==3);save('cases.json',cases)
 print(p['n'],p['belief']['choice'],p['choice_minus']['masked'],flush=True)
if __name__=='__main__':main()
