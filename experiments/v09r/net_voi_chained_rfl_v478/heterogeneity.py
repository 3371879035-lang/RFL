from brain478 import *
def estimate():
 result={};rows=read('short_samples.json')[-128:]
 for role in roles[:2]:
  w=[]
  for z in rows:
   a=z['ds'][:z['n']];x=np.asarray([l+a[0] for l in a],'f')
   u=forward(role,history(z['hist'][:1]),x)[0];p=sig(u)
   if role=='rfl':
    f=.9*(.85*np.tanh(u[:,7])+.15*(p[:,2]-p[0,2]))+.1*np.tanh(u[:,11])
   else:
    m=(p[:,2]+p[:,7]+p[:,11])/3;f=m-m[0]
   v=np.array(z['targets'])[:,:len(a),2];d=v-v[:,0:1]
   w.extend(((d.mean(0)-f)**2-d.var(0,ddof=1)/4)[1:])
  result[role]=float(np.sqrt(np.mean(w).clip(.01,.25)))
 put('tau.json',result);print(result)
if __name__=='__main__':estimate()
