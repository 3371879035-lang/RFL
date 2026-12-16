"""Readout ablation on exactly the paid field receipts. Forecast-only for alternatives not executed."""
from analyze448 import *
from learner448 import Planner,tf,ti,K
import torch
def main():
 d=load_data('field',('rt','X','q','c','s','reserve','check','pred','pred0'));S=Cluster(d['rt']);net=Planner('round_b');B=net.B;names=['unread','end_only','reach_and_end','changed_or_not_and_end','full'];ps={a:[] for a in names};targets=[];mask=[]
 with torch.no_grad():
  for t in range(0,len(d['rt']),96):
   ix=np.arange(t,min(t+96,len(d['rt'])));q=d['q'][ix,0];c=d['c'][ix,0];s=d['s'][ix,0];re=d['reserve'][ix];cols=np.array([relevant(int(x)) for x in re]);p,m,h,_,bt=net.net.heads(tf((d['X'][ix]-B['mx'])/B['sx']));ii=torch.arange(len(ix));ids=np.c_[q*J+c,re[:,None]*J+cols];L=net.net.laws(h,ti(ids)).exp();test=L[:,0];held=L[:,1:].reshape(len(ix),24,K,6,3).sum(-1);ac=np.arange(18)[None,:]//3;ay=np.arange(18)[None,:]%3;cat=(s//3)[:,None];end=(s%3)[:,None];mx=np.arange(len(ix))[:,None]
   raw=np.take_along_axis(d['check'][ix]//3,cols[:,None,:],2);targets.append(np.stack([(raw==v).mean(1) for v in range(6)],-1))
   for k in names:
    if k=='unread':z=p
    else:
     if k=='end_only':keep=ay==end
     elif k=='reach_and_end':keep=(ay==end)&(np.minimum(ac,3)==np.minimum(cat,3))
     elif k=='changed_or_not_and_end':keep=(ay==end)&(np.where(ac==5,3,ac)==np.where(cat==5,3,cat))
     else:keep=(ay==end)&(ac==cat)
     lk=(test*tf(keep)[:,None,:]).sum(-1);z=(p.clamp_min(1e-15).log()+bt[ii,ti(q),None]*lk.clamp_min(1e-15).log()).softmax(-1)
    ans=torch.einsum('bk,bjks->bjs',z,held).numpy();ps[k].append(ans)
    if k in ('unread','end_only','full'):
     ref=d['pred0'][ix,0] if k=='unread' else d['pred'][ix,ARMS.index('terminal') if k=='end_only' else 0];np.testing.assert_allclose(ans,ref[mx,cols],atol=7.e-6)
 y=np.concatenate(targets);vals={};wi=y[:,:,3:].sum(-1);mass=wi.sum(1);take=mass>0;yy=np.divide(y[:,:,3:],wi[:,:,None],out=np.zeros_like(y[:,:,3:]),where=wi[:,:,None]>0)
 for k,vs in ps.items():
  p=np.concatenate(vs);allb=(1+(p*p-2*p*y).sum(-1)).mean(-1);cp=p[:,:,3:]/p[:,:,3:].sum(-1,keepdims=True).clip(1e-12);cond=((1+(cp*cp-2*cp*yy).sum(-1))*wi).sum(-1)/np.maximum(mass,1.e-12);vals[k]=(allb,cond)
 con={}
 for l,r in [('full','unread'),('full','end_only'),('full','reach_and_end'),('full','changed_or_not_and_end'),('reach_and_end','end_only')]:
  con[l+' - '+r]=dict(all_event_Brier_adv_x1000=S.ci(1000*(vals[r][0]-vals[l][0])),signed_state_given_both_alive_Brier_adv_x1000=S.ci(1000*(vals[r][1]-vals[l][1]),take))
 out=dict(eligible_views=len(y),views_with_reached_held_coordinates=int(take.sum()),comparisons=con,scope='Same physical purchases and held interventions. Visibility and unsigned-state controls are offline forecasts only; no untested deployment values inferred.');wr(ROOT/'which_signal.json',out);print(enc(out))
if __name__=='__main__':main()

