from stats528 import *
def analyze():
 rows=raw('diag.pkl');assert len(rows)==171
 def block(rows):
  out={'n':len(rows)}
  y=np.stack([d['y'] for d in rows]);a=y[:,:,0];i=np.arange(len(rows))
  axis=np.array([d['axis'] for d in rows])
  for arm in ('r','s','r0','s0','r_final','s_final'):
   ix=np.array([d['pick'][arm[0]] if '_' in arm else d['choices'][arm] for d in rows])
   b=y[i,:,ix];Y=np.stack([(a!=3)&(b==3),(a==3)&(b!=3),((a&1)>0)&((b&1)==0),((a&2)>0)&((b&2)==0)],-1)
   Y=np.concatenate([Y,Y[i,:,axis+1][:,:,None]],2)
   sums=Y.sum((0,1));o=dict(events=sums,net=sums[0]-sums[1],damageOnly=((a==3)&(b==1)).sum(),vs_full=(ix!=np.array([d['choices'][arm[0]] for d in rows])).sum(),models={})
   for k in ['r','r0','s','s0']:
    v=np.stack([d['pred'][k] for d in rows])[i,ix];v[ix==0]=0
    p=np.c_[v,v[i,axis+1]]
    o['models'][k]=dict(expected=32*p.sum(0),brier=((Y-p[:,None,:])**2).mean((0,1)),net=32*(v[:,0]-v[:,1]).sum())
   out[arm]=o
  return out
 diff=[d for d in rows if d['choices']['r']!=d['choices']['s']]
 assert len(diff)==71
 return {k:block(x) for k,x in [('all',rows),('diff',diff),('same',[d for d in rows if d['choices']['r']==d['choices']['s']]),('diff1',[d for d in diff if d['axis']==1]),('diff2',[d for d in diff if d['axis']==2])] if x}
if __name__=='__main__':
 h=analyze();save('diag.json',h)
 for k,z in h.items():
  print(k,z['n'])
  for a in ['r','s','r0','s0','r_final','s_final']:
   o=z[a];print(a,o['events'],o['net'],o['damageOnly'],o['vs_full'])
   if k=='diff' and len(a)==1:
    for m,v in o['models'].items():print(m,v['expected'].round(1),round(v['net'],1))
