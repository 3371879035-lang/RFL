from gather import *
def draw(r):return run(r,None,'snr')
def main():
 rows=pool(draw,list(roots('snr')),12);pack('snr.pkl',rows)
 pts=[p for row in rows for p in row['pts']]
 out={}
 for key in ['direct','pair','relative','escape']:
  data=[]
  for p in pts:
   v=np.array(p['losses'],float)
   if key=='pair' and v.shape[1]!=5:continue
   x={'direct':v[:,0:1]-v[:,1:3],'pair':v[:,0:1]-v[:,3:],'relative':v[:,1:2]-v[:,2:3],'escape':p['y'][:,p['js'][1:2],2]-p['y'][:,p['js'][2:3],2]}[key]
   data.extend(x.T)
  a=np.array(data,float);noise=a.var(1,ddof=1).mean();signal=max(0.,a.mean(1).var(ddof=1)-noise/8)
  reps=8 if key=='escape' else 2
  out[key]=dict(n=len(a),noise=noise,signal=signal,reps=reps,reliability=signal/max(1.e-9,signal+noise/reps),half_corr=np.corrcoef(a[:,:4].mean(1),a[:,4:].mean(1))[0,1])
 out['n']=len(pts)
 # Fixed before training: relative reliability controls the relative contrast; standardize H units by observed second moment
 for k in ('direct','pair'):
  d=out[k];d['weight']=max(.02,d['reliability'])/max(1.,d['signal']+d['noise']/2)
 out['contrast']=out['escape']['reliability']
 print(out,flush=True);put('snr.json',out)
if __name__=='__main__':main()