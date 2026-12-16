"""Read-only decomposition of existing paired grades, not part of gate."""
from audit493 import interval,read,raw,sha
import numpy as np,json
from pathlib import Path
from collections import Counter
def center(v):return v-v.mean(-1,keepdims=True)
def measure(a,z):
 p=a['pts'][0];f=p['free'];y=z['y'][:,f,2].astype(float);v=p['pred']
 est={k:t[f,0].astype(float) for k,t in v.items()}
 m=est['post'];b=est['pre']
 r=center(y.mean(0)-b);d=center(m-b)
 yc=center(y);sig=((yc.sum(0)**2-(yc**2).sum(0))/(8*7)).mean()
 j,k=b.argmax(),m.argmax()
 obs=int((y[:,k]-y[:,j]).sum());cov=np.mean(d*r);m2=np.mean(d*d)
 info=dict(signal=sig,noise=np.mean(yc**2)-sig,brier_flat=np.mean(yc**2),alignment=2*cov,movement=m2,netgain=2*cov-m2,
   has_spread=int(np.ptp(y.mean(0))>0),all_fail=int(y.sum()==0),all_win=int(y.min()==1),has_split_tape=int(np.any(np.ptp(y,axis=1)>0)),
   contrast=np.mean(center(y[:4].mean(0))*center(y[4:].mean(0))),
   prev_increment=float((center(y)**2).mean()-(center(b-y)**2).mean()),after_increment=float((center(y)**2).mean()-(center(m-y)**2).mean()),
   changed=int(k!=j),good=int(obs>0),bad=int(obs<0),tie=int(obs==0 and k!=j),net=obs,top_post=int(y[:,k].sum()),top_summary=int(y[:,est['summary'].argmax()].sum()))
 return info
rows=raw('a.plan');grades=raw('a.grade')
parts={}
for row,z in zip(rows,grades):
 if z is None:continue
 p=row['pts'][0];d=measure(row,z)
 for tag in ['all',p['cat'],'early' if p['t']==2 else 'later','has_combo' if any(p['Q'][j][9]>=0 for j in p['free']) else 'singles']:
  parts.setdefault(tag,[]).append(d)
out={}
for tag,data in parts.items():
 means={k:np.mean([a[k] for a in data]) if k in ('signal','noise','brier_flat','alignment','movement','netgain','contrast','prev_increment','after_increment') else sum(a[k] for a in data) for k in data[0]}
 out[tag]=dict(n=len(data),**means)
out['signal_interval']=interval([z['signal'] for z in parts['all']])
results=read('RESULTS.json');dec=results['A']['decomp']
assert abs(out['all']['netgain']-dec['relative'])<1.e-10
out.update(common_share=dec['common']/dec['brier'],shift_share=dec['shift']/(dec['shift']+dec['rel_move']),frozen_sha256=sha('RESULTS.json'))
changes=[]
for row,z in zip(rows,grades):
 if z is None:continue
 p=row['pts'][0];f=p['free'];v=p['pred']
 j,k=[f[int(np.argmax(v[key][f,0]))] for key in ('pre','post')]
 if j==k:continue
 def item(i):
  return dict(q=p['Q'][i],t_vs_a=p['di'][i],prior=p['x'][i,56:68].tolist(),pre=v['pre'][i,0],post=v['post'][i,0],wins=int(z['y'][:,i,2].sum()))
 changes.append(dict(r=row['root'],category=p['cat'],i=item(0),a=p['a'],pre=item(j),post=item(k),margin=v['post'][k,0]-v['post'][j,0]))
margins=np.array([c['margin'] for c in changes])
out['changes']=dict(median_margin=np.median(margins),under_one_pp=int(sum(margins<.01)),same_time=sum(c['pre']['t_vs_a']==c['post']['t_vs_a'] for c in changes),including_i=sum(c['pre']['t_vs_a']==c['post']['t_vs_a']==c['i']['t_vs_a']>=0 for c in changes),rows=changes)
s=json.dumps(out,indent=2,default=lambda v:v.item())
if Path('analysis493.json').exists():assert read('analysis493.json')==json.loads(s)
else:Path('analysis493.json').write_text(s,encoding='utf8')
