"""Post-audit descriptive decomposition only; no new rollout, no decision rule."""
from audit492 import raw,read,interval,book
import numpy as np,json
from pathlib import Path
a=raw('a.plan');g=raw('a.grade')
r=read('RESULTS.json')
w=[];cal=[];margin=[];Q=chains=0
for row,z in zip(a,g):
 if z is None:continue
 p=row['pts'][0];j=p['free'];v=p['pred'];u=v['post'][j,0].astype(float);b=v['pre'][j,0].astype(float)
 Q+=len(j);chains+=sum(p['Q'][i][9]>=0 for i in j)
 y=z['y'][:,j,2].astype(float);d=u-b
 est=v['post'][z['js'][1:],1];obs=np.mean(z['losses'],0);delta=obs[0]-obs[1:3]
 cal.extend(zip(est,delta))
 w.append([d.mean()**2,d.var(),np.abs(d).mean(),np.abs(d-d.mean()).mean(),((b.mean()-y.mean(1))**2-(u.mean()-y.mean(1))**2).mean(),
 ((b-y-(b-y).mean(1,keepdims=True))**2-(u-y-(u-y).mean(1,keepdims=True))**2).mean(),np.ptp(y.mean(0)),np.ptp(u),np.max(y.mean(0))-y[:,u.argmax()].mean(),
 (p['a']==p['Q'][0]),p['ix']==15])
 margin.append([np.mean((v[k][j,0]-y)**2) for k in ('ordinary_post','post')])
m=np.mean(w,0);cal=np.array(cal)
out=dict(untried=Q,chain=chains,mean_move_power=m[0],relative_move_power=m[1],common_fraction=m[0]/sum(m[:2]),absolute_move=m[2],absolute_relative_move=m[3],common_gain=m[4],differential_gain=m[5],share=m[4]/(m[4]+m[5]),realized_range=m[6],predicted_range=m[7],hindsight_gap=m[8],full_window=sum(v[-1] for v in w),horizon_predicted=cal[:,0].mean(),horizon_actual=cal[:,1].mean(),horizon_corr=np.corrcoef(cal.T)[0,1],post_vs_strong=interval([a-b for a,b in margin]),relative_gain_ci=interval([v[5] for v in w]))
for i,tag in enumerate(['new','retry']):
 ix=[a for a in w if int(a[-2])==i]
 out[tag]=dict(n=len(ix),gain=np.mean([a[4]+a[5] for a in ix]),relative=np.mean([a[5] for a in ix]))
for i,tag in [(1,'masked'),(2,'strong')]:
 x=sorted(book(b[i])['fail']-book(b[0])['fail'] for b in raw('b.plan'))
 out[tag]=dict(win=sum(z>0 for z in x),tie=x.count(0),loss=sum(z<0 for z in x),best=x[-5:],worst=x[:5],median=np.median(x))
out['train_menus']=[]
for i in range(3):
 z=raw('fit%d.pkl'%i);pts=[p for row in z for p in row['pts']]
 out['train_menus'].append(dict(complete=sum(g['blocks'][-1]['nmem'] for g in z),chain=sum(sum(p['Q'][j][9]>=0 for j in p['free']) for p in pts),paired_forks=sum(len(p['losses'][0])==5 for p in pts),first_after_entry=sum(p['t']==2 for p in pts)))
data=json.dumps(out,indent=2,default=lambda x:x.item())
print(data)
if not Path('diagnosis.json').exists():Path('diagnosis.json').write_text(data,encoding='utf8')
