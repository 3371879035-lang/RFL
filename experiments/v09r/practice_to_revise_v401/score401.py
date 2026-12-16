"""Group separately by source/track. Averages inside each root first; full programs are scored once each."""
import csv,gzip,json,sys,pickle
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def hits(x):return dict(n=len(x),sum=round(float(sum(x)),8),mean=float(np.mean(x)) if len(x) else None,help=sum(z>0 for z in x),hurt=sum(z<0 for z in x),tie=sum(z==0 for z in x))
def main():
 r=P/sys.argv[1];audit=P/sys.argv[2];o=P/sys.argv[3];o.mkdir();au=j(audit/'audit.json');cfg=j(r/'start.json')['cfg'];sur=cfg['sources'];w=j(r/'practice_end.json');who=list(csv.DictReader((audit/'whole.csv').open(encoding='utf8')));kv=defaultdict(dict)
 for h in who:
  if h['phase']!='blind':continue
  key=(int(h['source']),h['track'],int(h['panel']),h['h'],h['root']);kv[key][h['model']]=dict(delta=int(h['delta']),u=int(h['u']),goal=int(h['goal_hit']),prot=h['protected']=='True',moved=h['intervened']=='True',steps=int(h['steps']))
 A=[json.loads(l) for l in gzip.open(audit/'cases.jsonl.gz','rt',encoding='utf8') if '"ph":"blind"' in l];groups={};source_rows=[];case_examples=[];full_rows=[]
 for name,choose in [('all',lambda i,k:True),('U',lambda i,k:k=='U'),('T',lambda i,k:k=='T'),*[(f'{i}_{kk}',lambda s,k,i=i,kk=kk:s==i and k==kk) for i in sur for kk in 'UT']]:
  ac=[u for u in A if choose(u['src'],u['k'])];wh=[v for k,v in kv.items() if choose(k[0],k[1])];wtab={};ords=['original','incumbent','direct','calibrated','ordinary','misbound','selected','first_only','native','dose_initial','dose_minute_10','dose_minute_20','dose_last']
  for arm in ords:
   hh=[v for v in wh if arm in v]
   if not hh:continue
   z=[v[arm] for v in hh];wtab[arm]={**hits([v['delta'] for v in z]),'goal_hit':sum(v['goal'] for v in z),'intervened':sum(v['moved'] for v in z),'relative_native':hits([v[arm]['u']-v['native']['u'] for v in hh if 'native' in v]),'vs_ordinary':hits([v[arm]['u']-v['ordinary']['u'] for v in hh])};full_rows.append(dict(group=name,model=arm,**{k:v for k,v in wtab[arm].items() if not isinstance(v,dict)}))
  arms=['adaptive','unread','history','random','first_only_read','copy','foreign','always_close','always_wait','raw','first_proposal']
  stab={};cmp={};raw={key:[] for key in ['now_minus_close','now_minus_wait','wait_minus_close','oracle_immediate_gain','oracle_any_gain','forecast_now_minus_wait','forecast_now_minus_close','per_root_yoke','direct_per_suffix_yoke','query_act_diff','query_predicted_diff','forecast_top_actual']};ct=Counter();forecast=defaultdict(list)
  for c in ac:
   f=np.array(c['future']);Y=f.mean(0);n=c['nom'];b=c['best'];q=c['q'];pr=np.array(c['prior']);g=c['goal'];pos=[t for t in range(4) if t!=n];sel=c['selection'];a=sel['adaptive'];pa=c['nomination'];ct['families']+=1;ct['suffixes']+=len(f);ct['nonempty_bothsigns_at_a_single_immediate_request']+=any(np.min(f[:,j])<0<np.max(f[:,j]) for j in pos);ct['strict_wait_changes_sign_for_prenominated_now']+=int(Y[b]*(Y[b]-Y[5])<0);ct['tie_or_sign_change_now_vs_different_reference']+=int(np.sign(Y[b])!=np.sign(Y[b]-Y[5]));ct['some_wait_positive']+=int(np.any(f[:,5]>0));ct['some_wait_negative']+=int(np.any(f[:,5]<0));ct['control_can_react_cases']+=any(p['wait'] is not None for p in c['paths']);ct['wait_physical_different_cases']+=any(p['wait_div'] for p in c['paths']);ct['wait_reacts_suffixes']+=sum(p['wait'] is not None for p in c['paths']);ct['wait_phys_diff_suffixes']+=sum(p['wait_div'] for p in c['paths']);ct['probe_no_terminal_gain_difference']+=int(c['probe'][0]==0);ct['zero_despite_real_execution_change']+=int(c['probe'][0]==0 and c['probe'][1] is not False and c['probe'][1]==1)
   for key,value in [('now_minus_close',Y[b]),('now_minus_wait',Y[b]-Y[5]),('forecast_now_minus_close',pr[b]),('forecast_now_minus_wait',pr[b]-pr[5]),('wait_minus_close',Y[5]),('oracle_immediate_gain',max(Y[pos])),('oracle_any_gain',max(Y)),('query_act_diff',Y[q]-Y[5]),('query_predicted_diff',pr[q]-pr[5]),('forecast_top_actual',Y[pa])]:raw[key].append(float(value))
   yy=c['yoked'];raw['per_root_yoke'].append(np.mean([z[0] for z in yy]));raw['direct_per_suffix_yoke']+=[z[0] for z in yy];ct['swapped_script_distinct']+=sum(z[1] for z in yy);ct['swapped_paths_differ']+=sum(z[2] for z in yy);ct['swapped_trials']+=len(yy)
   ct['question_not_immediate_favorite']+=int(q!=b);ct['nonzero_information_rank_spread']+=int(c.get('span_ev',0)>1e-10);ct['query_'+str(q)]+=1
   early=sel['adaptive_before'];ct['current_question_changes_nom_vs_unread']+=c['plan']['adaptive']!=c['plan']['unread'];ct['confirm_flips_decision']+=a!=early;ct['adaptive_tried_now']+=pa!=5;ct['adaptive_kept_now']+=a<4
   pp=np.array(c['score']);pfin=c['post']
   for key,val in [('error_before',np.mean((pr[pa]-f[:,pa])**2)),('error_afterfirst',np.mean((pp[pa]-f[:,pa])**2)),('error_afterconfirm',np.mean((pfin-f[:,pa])**2)),('forecast_before',pr[pa]),('forecast_after',pfin),('actual_nominee',Y[pa])]:forecast[key].append(float(val))
   if name=='all' and Y[a]!=Y[sel['unread']]:
    o1=sel['unread'];case_examples.append(dict(source=c['src'],track=c['k'],root=c['root'],cut=c['cut'],frame=c['frame'],q=q,probe=c['probe'],check=c['confirmation'],nom=pa,adaptive=a,unread=o1,delta=(f[:,a]-f[:,o1]).tolist(),adaptive_gain=f[:,a].tolist(),unread_gain=f[:,o1].tolist()))
  for arm in arms:
   inc=[c for c in ac if arm in c['selection']];arr=[float(np.asarray(c['future']).mean(0)[c['selection'][arm]]) for c in inc]
   stab[arm]={**hits(arr),'uses_immediate':sum(c['selection'][arm]<4 for c in inc),'uses_wait':sum(c['selection'][arm]==5 for c in inc)}
   dd=[float((np.asarray(c['future'])[:,c['selection']['adaptive']]-np.asarray(c['future'])[:,c['selection'][arm]]).mean()) for c in inc];cmp[arm]={**hits(dd),'different':sum(c['selection'][arm]!=c['selection']['adaptive'] for c in inc)}
   source_rows.append(dict(group=name,control=arm,**cmp[arm]))
  groups[name]=dict(whole=wtab,local=stab,adaptive_minus=cmp,choices=ct,immediate_vs_wait={k:hits(v) for k,v in raw.items()},nominee={k:np.mean(v) if len(v) else None for k,v in forecast.items()})
 stats={};model_records=[]
 for i in sur:
  for k in 'UT':
   with (r/str(i)/(k+'_last.pkl')).open('rb') as f:md=pickle.load(f)
   with (r/str(i)/(k+'_last_observer.pkl')).open('rb') as f:obs=pickle.load(f)
   stats[str(i)+k]=dict(stats=md['stats'],independent_practice_targets=obs.n,incumbent=md['inc'].name,depth=len(md['inc'].heads),trial_selected=j(r/str(i)/'selection_before_blind.json')['selected'][k])
 def save(name,rows):
  if rows:
   with (o/name).open('x',newline='',encoding='utf8') as f:wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
 save('by_source.csv',source_rows);save('whole_by_source.csv',full_rows)
 ed=dict(groups=groups,waves=w,stats=stats,reviewed=len(au['reviews']),adopted=sum(a['adopted'] for _,_,_,a in au['reviews']),raw=au['raw'],examples=sorted(case_examples,key=lambda a:-abs(sum(a['delta'])))[:26],elapsed=au['wall'])
 with (o/'findings.json').open('x',encoding='utf8') as f:json.dump(ed,f,separators=(',',':'),ensure_ascii=False,default=lambda x:x.item())
 print('blind cases',len(A),'whole',len(kv),'reviewed/adopted',ed['reviewed'],ed['adopted'])
if __name__=='__main__':main()
