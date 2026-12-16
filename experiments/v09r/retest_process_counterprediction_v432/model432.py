from shared432 import *
def soft(x):
 a=np.exp(x-np.max(x,axis=-1,keepdims=True));return a/a.sum(axis=-1,keepdims=True)
def sigmoid(x):return np.exp(-np.logaddexp(0.,-x))
class ProcessNet:
 def __init__(self,p=None):
  with np.load(p if p is not None else P32/'fit'/'net.npz') as z:self.__dict__.update(dict(z))
 def prob(self,x):
  xx=np.atleast_2d(np.asarray(x,dtype=np.float32));n=len(xx);h=np.maximum(0,((xx-self.mu)/self.sd)@self.w0+self.b0);h=np.maximum(0,h@self.w1+self.b1);J=soft((h@self.wj+self.bj).astype(float)).reshape(n,5,2)
  pair=np.arange(10);cc=np.concatenate((np.eye(5,dtype=np.float32)[pair//2],np.eye(2,dtype=np.float32)[pair%2]),axis=1);v=h@self.wd[:h.shape[1]];u=cc@self.wd[h.shape[1]:];hh=np.maximum(0,v[:,None,:]+u[None,:,:]+self.bd);L=soft((hh@self.wo+self.bo).astype(float).reshape(n,5,2,24,4));return J,L
def information(J,L):
 # J: n,z,h ; L: n,z,h,feature,m. Discrimination from direction, not a missing timestamp.
 q=J/J.sum(2,keepdims=True);vis=1-L[:,:,:,:,3];pooled=(q[:,:,:,None]*vis).sum(2);C=L[:,:,:,:,:3]/vis[:,:,:,:,None];mix=(q[:,:,:,None,None]*C).sum(2)
 info=(J[:,:,:,None,None]*C*(np.log(C)-np.log(mix[:,:,None]))).sum((2,4));return np.maximum(0,(info*pooled).sum(1))
def direction_log(L,m):
 if m==3:return 0.
 v=L[:,m]/L[:,:3].sum(1);return float(np.log(v[1]/v[0]))
def gain_features(x,z,prior,base):
 return np.stack(np.broadcast_arrays(np.ones_like(z,dtype=float),2*x[...,1]-1,2*x[...,2]-1,2*x[...,3]-1,z,2*prior-1,base),axis=-1)
def before_retest(x,net,fit,oldj,randj):
 x=np.asarray(x,dtype=np.float32);J,L=net.prob(x);info=information(J,L)[0];J,L=J[0],L[0];prior=J[:,1]/J.sum(1);z=np.arange(-2,3);base=pred(fit['base'],with_extra(np.repeat(x[None],5,axis=0),z));gg=gain_features(x,z,prior,base)@(np.array(fit['bridge'])/fit['bridge_scale']);views={}
 for name,j in [('choice',int(np.argmax(info))),('random',int(randj)),('reuse',int(oldj))]:
  cell=L[:,:,j,:];conditional=cell[:,:,:3]/cell[:,:,:3].sum(2,keepdims=True);lr=np.concatenate((np.log(conditional[:,1]/conditional[:,0]),np.zeros((5,1))),axis=1);post=sigmoid(np.log(prior/(1-prior))[:,None]+fit['temperature']*lr);post[:,3]=prior;value=base[:,None]+(post-prior[:,None])*gg;pre=(J[:,:,None]*cell).sum(0)/J.sum(0)[:,None]
  views[name]=dict(j=j,by_h_before=pre.tolist(),by_z_h=cell.tolist(),p1=post.tolist(),value=value.tolist(),action=(value>0).astype(int).tolist())
 return dict(joint_z_h=J.tolist(),all_information=info.tolist(),p1_by_z=prior.tolist(),net_only_value=base.tolist(),net_only_action=(base>0).astype(int).tolist(),value_per_belief_unit=gg.tolist(),views=views)
def act432(plan,net_score,events,ordinary_sum):
 z=net_score+2;r={'masked':plan['net_only_action'][z],'ordinary3':int(ordinary_sum+net_score>0)}
 for s,data in plan['views'].items():r[s]=data['action'][z][events[s]['event']]
 return r
def whole_with_reads(job,tar,card):
 b,ref=original(job,10);E,r,ep=job.E,job.r,job.ep;h,bn,g=r['h'],r['bn'],r['g'];rules=[job.opts[a] for a in job.ps[tar]]
 if len(rules)==1:v=ev.xrun(E,h,10,ep,bn,*rules[0])
 else:v,_=combined(E,h,10,ep,bn,rules)
 cd=paircode(b['bit'],v['bit'],uc(v['bit'],ref['bit'],g)-uc(b['bit'],ref['bit'],g));w={s:one(b['tr'],b['sub'],v['tr'],v['sub'],part['j']) for s,part in card['views'].items()}
 return [b['sid'],ref['sid'],{tar:v['sid']}],int(cd),w
