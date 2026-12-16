from fork_model396v2 import *
def anchored_features(z,u,H):
 n=len(u);ii=np.arange(n);dep=(np.arange(4)[None,:]!=u[:,None]).astype(float);b=H['base']-H['base'][ii,u,None];r=H['p']-H['p'][ii,u][:,None,:];g=(z['g']==2).astype(float)
 return np.concatenate((dep[:,:,None],b[:,:,None],r, (dep*g[:,None])[:,:,None]),axis=2)
def fitted(x,y,prior):
 return np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@y+prior)
class Route396(Binder):
 def __init__(self,th,i,k,role):
  super().__init__(th);xs=[];ys=[];rg=[];self.a360={};d0=HERE/'fork2'/str(i);C=js(HERE/'fork2/start.json')['cfg'];self.train_ids=[]
  for j in range(C['stages']):
   d=d0/f'{j:03}_practice'
   if not (d/'experienced_quartets.json').is_file():continue
   z=pubz(arr(d/'public_before.npz'),k);orig=arr(d/(k+'_before_upstream.npz'));H={'p':orig['pi'].astype(float),'base':orig['expected_base'].astype(float)};u0=orig['original_early'];fm=phi(z,H);ff=anchored_features(z,u0,H);before=js(d/'before_four_outcomes.json')[k][role];ask=js(d/'questions_before_fork.json')[k][role];paid=js(d/'experienced_quartets.json')[k][role]
   for t,ans,post in zip(ask,paid,before):
    h=t['h'];u,v=t['u'];a=t['a'];f=ans['F'];cap=ans['kappa'];assert t['root']==z['ids'][h] and u!=v
    obs=np.asarray(post['p']);wr0=self.w[a].copy();self.learn(dict(t,true_kappa=cap),obs,f,fm[h,v]-fm[h,u],t['pre_baseline'][1]-t['pre_baseline'][0]);assert np.allclose(self.w[a],ans['after'])
    xs.append(ff[h,v]-ff[h,u]);ys.append(cap);self.train_ids.append(int(z['ids'][h]))
   if len(ys)==24:self.a360['half']=self.estimate(xs,ys)
  assert len(ys)==len(set(self.train_ids))==48;self.consolidate();self.a360['relative']=self.estimate(xs,ys);xx=np.asarray(xs)[:,:1];self.a360['constant']=fitted(xx,np.array(ys),np.zeros(1))
 @staticmethod
 def estimate(xs,ys):
  x=np.asarray(xs);a=np.zeros(x.shape[1]);a[1]=1;return fitted(x,np.asarray(ys),a)
 def choices(self,z,u,fo,fm,mode):
  if mode not in self.a360:return super().choices(z,u,fo,fm,mode)
  w=self.w;f=anchored_features(z,u,fo);co=self.a360[mode];cost=f[:,:,:len(co)]@co;tail=(np.einsum('nucam,am->nuca',fo['r'],w,optimize=True).max(3)*fo['p']).sum(2);v=np.where(z['legal'],cost+tail,-1e10);a=v.argmax(1);idx=np.arange(len(u));return np.where(v[idx,u]>=v[idx,a],u,a),w

