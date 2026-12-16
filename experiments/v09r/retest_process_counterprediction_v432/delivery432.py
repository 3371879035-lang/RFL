"""In the deployment ticket, each score's coefficient multiplies all four directions in its row."""
from model432 import *
def before_retest(x,net,fit,oldj,randj):
 x=np.asarray(x,dtype=np.float32);J,L=net.prob(x);info=information(J,L)[0];J,L=J[0],L[0];prior=J[:,1]/J.sum(1);z=np.arange(-2,3);base=pred(fit['base'],with_extra(np.repeat(x[None],5,axis=0),z));gg=gain_features(x,z,prior,base)@(np.array(fit['bridge'])/fit['bridge_scale']);views={}
 for name,j in [('choice',int(np.argmax(info))),('random',int(randj)),('reuse',int(oldj))]:
  cell=L[:,:,j,:];conditional=cell[:,:,:3]/cell[:,:,:3].sum(2,keepdims=True);lr=np.concatenate((np.log(conditional[:,1]/conditional[:,0]),np.zeros((5,1))),axis=1);post=sigmoid(np.log(prior/(1-prior))[:,None]+fit['temperature']*lr);post[:,3]=prior;value=base[:,None]+(post-prior[:,None])*gg[:,None];pre=(J[:,:,None]*cell).sum(0)/J.sum(0)[:,None]
  views[name]=dict(j=j,by_h_before=pre.tolist(),by_z_h=cell.tolist(),p1=post.tolist(),value=value.tolist(),action=(value>0).astype(int).tolist())
 return dict(joint_z_h=J.tolist(),all_information=info.tolist(),p1_by_z=prior.tolist(),net_only_value=base.tolist(),net_only_action=(base>0).astype(int).tolist(),value_per_belief_unit=gg.tolist(),views=views)
def world432_delivery(i,o):
 cfg=read(ev.S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=941143200000,blind=942143200000);cfg['seed']=43218432;S,lb,ip,e,l=ev.sameC((cfg,o/'capture'),i,None);md,_=front(i)
 return cfg,S,lb,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
