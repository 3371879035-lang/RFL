from brain489 import *
def estimate():
 result={};rows=read('short_samples.json')[-128:]
 for role in roles[:2]:
  w=[]
  for z in rows:
   a=z['ds'][:z['n']];x=np.asarray([l+a[0] for l in a],'f')
   u=forward(role,history(z['hist'][:1]),x)[0];p=sig(u)
   p0,u0,w0,X=residual(role,z['hist'][:1],a,0)
   t=np.clip(p0[:,:3]+(X*weights(role)).sum(2)*np.clip(context_gate(p0,z['hist'][:1])@gateparams(role)['alpha'],0,1),0,1)[:,2];f=t-t[0]
   if role=='rfl':
    tr=sig(transition_features(u,t,0)@gateparams(role)['trans'].T)
    f=(1-t[0])*tr[:,0]-t[0]*tr[:,1];f[0]=0
   v=np.array(z['targets'])[:,:len(a),2];d=v-v[:,0:1]
   w.extend(((d.mean(0)-f)**2-d.var(0,ddof=1)/4)[1:])
  result[role]=float(np.sqrt(np.mean(w).clip(.01,.25)))
 put('tau.json',result);print(result)
if __name__=='__main__':estimate()
