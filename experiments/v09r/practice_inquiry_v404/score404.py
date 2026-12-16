from pathlib import Path
from collections import Counter,defaultdict
import json,sys,gzip,csv
import numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def rows(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for s in f:yield json.loads(s)
def dif(a):
 a=np.asarray(a);return [float(a.mean()),int((a>0).sum()),int((a<0).sum()),int((a==0).sum())]
def keys(r):
 v=tuple(v if v in (0,2) else 3 if v==r['sg'] else 1 for v in r['actual1']);k=(r['first_joint'],);p=k+(v,);return [k,p,p+(r['dim'],len(r['ts'])>1,r['g'])]
def baselines(table,r):
 zeros=np.zeros(2);vs=[table.get(s,zeros) for s in keys(r)];p=.5
 for i,x in enumerate(vs):
  y=x-vs[i+1] if i+1<len(vs) else x;p=(y[1]+8*p)/(y[0]+8)
 return p
def summary(R):
 if not R:return {'n':0}
 N=len(R);m=R[0]['q'];out={}
 for n in m:
  per=[];forig=0;choose=Counter()
  for r in R:
   k=r['loc'][n];q=r['q'][n];p=r['keep'][n];pp=r['pred'][n] if 'pred'in r else None;choose.update(second_else=int(q!=0),switch_loc=int(k!=0),edit_nom=int(r['nom'][n]>=2),edit_retained=int(p>=2),retain_alt=int(p!=0),confirm_reverses=int(p!=(r['nom'][n] if r['dec'][n][0]>0 else 0)),found_other_kept=int(k!=0 and p>=2),second_changed_vs_active=int(q!=r['q']['active']),physical_second_changed_vs_active=int(r['second_physical'][n]),physical_final_changed_vs_active=int(r['physical_vs'][n]))
  support=[r['support'][n] for r in R];g=[r['raw_gain'][n] for r in R]
  out[n]=dict(choices=choose,support=float(np.mean(support)),local_active_minus=dif([r['support']['active']-r['support'][n] for r in R]),gain=float(np.mean(g)),utility_active_minus=dif([r['raw_gain']['active']-r['raw_gain'][n] for r in R]),brier_chosen=np.mean([r['brier'][n] for r in R],0).tolist(),logical_steps=float(np.mean([r['cost'][n] for r in R])))
 fbs=Counter();pfirst=[]
 for r in R:
  y=np.array(r['joint_by_tick'][0]);z=[r['p0'][0],r['p1'][0],r['first_joint'],r['freq']];pfirst.append([float(np.mean((v-y)**2)) for v in z]);fbs['anticipated_diff']+=int(r['prior2']!=r['q']['active']);fbs['q_vs_static']+=int(r['q']['active']!=r['q']['static']);fbs['q_vs_solo_scalar']+=int(r['q']['active']!=r['q']['solo_scalar']);fbs['same_local_vs_scalar']+=int(r['loc']['active']==r['loc']['yoked_scalar']);fbs['whole_final_diff_vs_same_scalar']+=int(idplan(r,'active')!=idplan(r,'yoked_scalar'));fbs['future_effect_varies_by_tick']+=int(np.ptp(np.mean(r['joint_by_tick'],axis=1))>0)
 return dict(n=N,first_supported=sum(r['first_joint'] for r in R),first_brier_before_after_copy_frequency=np.mean(pfirst,0).tolist(),roles=out,inquiry=fbs)
def idplan(r,n):
 p=r['keep'][n];return (p,r['loc'][n] if p>=2 else 0)
def main():
 d=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();A=j(d/'audit.json');T=defaultdict(dict);R=[]
 for r in rows(d/'cases.jsonl.gz'):
  if r['ph']=='blind':R.append(r);continue
  tb=T[r['i'],r['k']];y=[1,np.mean(r['joint_by_tick'][0])]
  for v in keys(r):
   if v not in tb:tb[v]=np.zeros(2)
   tb[v]+=y
 for r in R:r['freq']=baselines(T[r['i'],r['k']],r)
 M=[r for r in R if len(r['ts'])>1];sub={'all':R,'multi':M,'first_supported_multi':[r for r in M if r['first_joint']],'first_not_supported_multi':[r for r in M if not r['first_joint']],'first_equal_terminal_multi':[r for r in M if len(set(r['first_y']))==1]}
 for i in sorted(set(r['i'] for r in R)):sub['source_'+str(i)]=[r for r in M if r['i']==i]
 for k in 'UT':sub['track_'+k]=[r for r in M if r['k']==k]
 agg={k:summary(v) for k,v in sub.items()};(out/'result.json').write_text(json.dumps({'audit':A,'groups':agg},ensure_ascii=False,separators=(',',':')),encoding='utf8')
 with (out/'groups.csv').open('x',encoding='utf-8-sig',newline='') as f:
  w=csv.writer(f);w.writerow(['group','N','method','chose_second_other','local_rate','mean_task_delta','local_diff_active','local_higher','local_lower','local_equal','task_diff_active','task_higher','task_lower','task_equal','steps'])
  for k,ss in agg.items():
   for n,z in ss.get('roles',{}).items():w.writerow([k,ss['n'],n,z['choices']['second_else'],z['support'],z['gain'],*z['local_active_minus'],*z['utility_active_minus'],z['logical_steps']])
 ex={}
 for name,cond in [('first_wrong_switch',lambda r:not r['first_joint'] and r['q']['active']!=0 and r['loc']['active']!=0),('local_help',lambda r:r['support']['active']>r['support']['repeat']),('local_hurt',lambda r:r['support']['active']<r['support']['repeat']),('goal_help',lambda r:r['raw_gain']['active']>r['raw_gain']['repeat']),('goal_hurt',lambda r:r['raw_gain']['active']<r['raw_gain']['repeat'])]:
  z=next((a for a in M if cond(a)),None)
  if z:ex[name]=z
 (out/'examples.json').write_text(json.dumps(ex,indent=2),encoding='utf8');print({k:(v['n'],v['roles']['active']['support'],v['roles']['repeat']['support']) for k,v in agg.items() if v['n'] and k in ('all','multi')})
if __name__=='__main__':main()
