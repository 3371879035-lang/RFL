from audit405 import *
import csv,statistics
def avg(v):return sum(v)/len(v) if len(v) else None
def delta(x):
 x=np.asarray(x,float);return dict(n=len(x),mean=float(x.mean()) if len(x) else None,wlt=tri(x))
def train_summary(R):
 out={}
 for s in roles:
  z=[r['gr'][s] for r in R];f=[v for v in z if v['offer']];d=[v for v in f if v['paired']]
  out[s]=dict(n=len(z),offer=len(f),paired=len(d),fresh=len(z)-len(d),changed=sum(v['pick']!=v['first'] for v in z),paid_episodes=8*len(z),steps=np.sum([v['steps'] for v in z],0).tolist(),triage_positive=sum(v['adv']>0 for v in f),first_goal=avg([v['initial'][2] for v in z]),revisit_goal=avg([v['second'][2] for v in z]),memory_read_available=sum(v['nmem']>0 for v in z))
  if z and 'actor_steps' in z[0]:out[s].update(actions=4*len(z)+len(d),refs=4*len(z)-len(d),actor_steps=sum(v['actor_steps'] for v in z),reference_steps=sum(v['ref_steps'] for v in z))
 return out
def blind_summary(R):
 if not R:return dict(n=0)
 n=len(R);groups={};pools=[];pair_obs=[];pool2=[]
 for r in R:
  fs=np.array(r['future']);fu=fs[:,:,0].mean(0);su=fs[:,:,1].mean(0);l=r['gr']['feedback'];cf=r['cf']
  if cf:
   a=cf['picks'];tp=l['paired'];pr=fu[a['rich']];fr=fu[a['fresh']]
   pools.append(dict(i=r['i'],k=r['k'],rt=r['rt'],selected=int(tp),adv=l['adv'],gain=pr-fr,actual=float(fu[l['pick']]),forced_pair=pr,forced_fresh=fr,uniform=(pr+fr)/2,follow=fu[a['simple']],scalar=fu[a['terminal']],richlocal=pr,samelocal=a['rich']==a['terminal'],rlpath=r['paths'][a['rich']][a['terminal']],gactual=su[l['pick']],gpair=su[a['rich']],gfresh=su[a['fresh']],local=cf['local'],persist=cf['future_local'],touched=cf['trigger'],moved=cf['changed'],EP=fu[2]-fu[1],PB=fu[1]-fu[0],E=fu[2]-fu[0],gEP=su[2]-su[1],low_local=cf['probe'][2]-cf['probe'][1],terminal_equal=len(set(cf['probe']))==1,richpick=a['rich'],scapick=a['terminal']))
 for s in roles:
  first=[];re=[];first_goal=[];re_goal=[];beforeB=[];vsord=[];vsog=[];vsbase=[];vsfirst=[];compP=[];compE=[];recur=[];rec0=[];rootpos=[];altp=[];decp=[];natord=[];natgord=[];nd=[]
  for r in R:
   q=r['gr'][s];v=np.array(r['future']);y=v[:,:,0].mean(0);g=v[:,:,1].mean(0);i=q['first'];k=q['pick'];base=r['gr']['ordinary'];sy0=q['initial'];b=U(sy0);first.append(b);first_goal.append(sy0[2]);beforeB.append(b-U(r['natural'][0]));natord.append(b-U(base['initial']));natgord.append(sy0[2]-base['initial'][2]);nd.append(r['natural'][i][2]-r['natural'][0][2]);re.append(y[k]);re_goal.append(g[k]);vsord.append(y[k]-y[base['pick']]);vsog.append(g[k]-g[base['pick']]);vsbase.append(y[k]-y[0]);vsfirst.append(y[k]-y[i]);altp.append(r['paths'][k][i]);decp.append(k!=i);p=(y[1]-y[0]) if k in (1,2) else 0.;e=y[2]-y[1] if k==2 else 0.;assert abs(p+e-(y[k]-y[0]))<1e-9;compP.append(p);compE.append(e)
   if not sy0[2]:recur.append(1-g[k]);rec0.append(1-g[i]);rootpos.append(g[k]-g[i])
  misc=train_summary(R)[s];groups[s]=dict(**misc,first_u=avg(first),initial_goal=avg(first_goal),first_vs_B=delta(beforeB),first_goals_vs_B=delta(nd),first_vs_ordinary=delta(natord),first_goals_vs_ordinary=delta(natgord),future_u=avg(re),future_goal=avg(re_goal),future_vs_ordinary=delta(vsord),future_goals_vs_ordinary=delta(vsog),future_vs_B=delta(vsbase),future_vs_original=delta(vsfirst),repeated_failure=avg(recur),same_first_repeated_failure=avg(rec0),recovered_vs_same=delta(rootpos),parent_delta=avg(compP),edit_delta=avg(compE),step_delta_paths=avg(altp),different_whole_count=int(sum(decp)))
 d={}
 def rout(q):
  n=len(q)
  if not n:return {'n':0}
  gd=[r['gain'] for r in q];use=[r['actual'] for r in q];diff=[r for r in q if r['gain']!=0];ls=[r for r in q if not r['samelocal']]
  return dict(n=n,chose_pair=sum(r['selected'] for r in q),pair_effect=delta(gd),actual=avg(use),always_pair=avg([r['forced_pair'] for r in q]),always_fresh=avg([r['forced_fresh'] for r in q]),vs_always_paired=delta([r['actual']-r['forced_pair'] for r in q]),vs_always_fresh=delta([r['actual']-r['forced_fresh'] for r in q]),vs_random=delta([r['actual']-r['uniform'] for r in q]),has_consequence=len(diff),right_direction=sum((r['gain']>0)==bool(r['selected']) for r in diff),rich_vs_terminal=delta([r['richlocal']-r['scalar'] for r in q]),rich_vs_follow=delta([r['richlocal']-r['follow'] for r in q]),rich_terminal_different=len(ls),physical_change_rate=avg([r['rlpath'] for r in q]),paid_local_repeat=avg([r['persist'] for r in q]),EminusP=delta([r['EP'] for r in q]),PminusB=delta([r['PB'] for r in q]),complete_edit_vs_B=delta([r['E'] for r in q]),goal_EminusP=delta([r['gEP'] for r in q]),predicted_adv_mean=avg([r['adv'] for r in q]),route_mse=avg([(r['adv']-r['gain'])**2 for r in q]),zero_route_mse=avg([r['gain']**2 for r in q]))
 for name,f in [('eligible',lambda v:True),('actually_paired',lambda v:v['selected']),('actually_fresh',lambda v:not v['selected']),('pilot_terminal_tie',lambda v:v['terminal_equal']),('pilot_direction_yes',lambda v:v['local']),('pilot_direction_no',lambda v:not v['local']),('pilot_edit_changed_trajectory',lambda v:v['moved']),('pilot_edit_not_triggered',lambda v:not v['touched'])]:d[name]=rout([v for v in pools if f(v)])
 return dict(n=n,methods=groups,route=d)
def main():
 audit=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();a=j(audit/'audit.json')
 with gzip.open(audit/'roots.jsonl.gz','rt',encoding='utf8') as f:R=list(map(json.loads,f))
 tr=[v for v in R if v['ph']=='practice'];bl=[v for v in R if v['ph']=='blind'];m=blind_summary(bl);sets={};S={v['i'] for v in R}
 for i in sorted(S):
  for k in 'UT':sets[f'{i}:{k}']=blind_summary([r for r in bl if r['i']==i and r['k']==k])
 h=dict(training=train_summary(tr),blind=m,source_track=sets,admissions={s:[sum(v[8] for v in a['admissions'] if v[3]==s),sum(v[3]==s for v in a['admissions'])] for s in roles},all_physical=a['cost'],screen=a['screen'],reviews=dict(steps=a['review_steps'],logical_episodes_per_arm=a['review_num_per_group']*3),worker_time=[[q['source'],q['training'],q['seconds']] for q in a['workers']],raw_completion_wall=a['wall']);(out/'result.json').write_text(enc(h),encoding='utf8')
 with (out/'source_track.csv').open('x',newline='',encoding='utf8') as f:
  writer=csv.writer(f);writer.writerow(['source_track','method','n','intake_goal','future_goal','future_utility','paired','other_practice','steps','delta_vs_ordinary','delta_parent','delta_edit'])
  for label,ss in sets.items():
   for s,z in ss['methods'].items():writer.writerow([label,s,ss['n'],z['initial_goal'],z['future_goal'],z['future_u'],z['paired'],z['fresh'],sum(z['steps']),z['future_vs_ordinary']['mean'],z['parent_delta'],z['edit_delta']])
 print('practice, blind:',len(tr),len(bl),'eligible:',m['route']['eligible']['n'])
if __name__=='__main__':main()

