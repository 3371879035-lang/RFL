"""Post-stop distribution check: cross-fitted calibration records vs fixed-menu holdout, not a new decision rule."""
from audit511 import *
assert read('RESULTS.json')['decision']=='STOP_F'
def stats(values):
 p,y,a=np.array(values).T
 def unit(i):return dict(n=int(i.sum()),pred=p[i].mean(),outcome=y[i].mean(),integrity_first=np.mean(a[i]==2))
 return dict(total=unit(np.ones(len(p),bool)),reject=unit(p<=0),accept=unit(p>0))
fixed=[(g,h[0]) for g,h in zip(raw('F.menu'),raw('F.bits'),strict=True) if h is not None]
out={}
for arm in ['11_gen','11_all','00','10','d','s']:
 k=arm if arm in 'sd' else 'r'
 path=Path(arm) if arm in ['11_gen','00','10'] else Path('.')
 z=raw(path/'oof.pkl')[k]
 axis=[g['v']['bit'] for g in raw(path/'post.plan') if 'arms' in g]
 e=[];r=[]
 for g,y in fixed:
  u=g['bids'][arm];i=u['j'];p=u['delta']
  w=(y==3).mean(0);t=w[i]-w[0]
  e.append([p,t,g['v']['bit']])
  r.append(32*t*(int(u['raw_gain']>0)-int(p>0)))
 out[arm]=dict(cal=stats(list(zip(z['oof'],z['y'],axis))),fixed=stats(e),raw_sign_minus_calibrated=ci(r),net=sum(r))
save('calibration_check.json',out)
for k,v in out.items():
 print(k,v['net'],*[round(v['raw_sign_minus_calibrated'][j],4) for j in ['lo','hi']])
 for key in ('cal','fixed'):
  print(key,[(x['n'],round(x['pred'],4),round(x['outcome'],4),round(x['integrity_first'],4)) for x in v[key].values()])
