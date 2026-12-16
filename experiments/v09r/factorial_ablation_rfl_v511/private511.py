"""Reserved 16/144 hidden units. Zero trunk updates from private objectives."""
from core511 import *
from pair511 import anchor_error
import torch
import torch.nn.functional as F
torch.set_num_threads(2)
def visible(g,arm):
 return brief(g['m'],g['x']) if arm=='d' else (g['m'],g['x'])
def views(w,g,arm):
 m,x=visible(g,arm);s=m.copy();s[1,42:CUT]=0
 return np.stack([np.concatenate(branch(w,h,q,cache=True),-1)
    for h,q in [(m,x[:,:X]),(s,np.c_[x[:,:BASE],x[:,X:]])]])
def initial(w):
 return [torch.tensor(w[k][ix],requires_grad=True) for k,ix in [
  ('mix.2.weight',np.s_[128:]),('mix.2.bias',np.s_[128:]),('mix.4.weight',np.s_[:,128:])]]
def predict(params,x,axis):
 W,b,V=params
 d=F.linear(F.relu(F.linear(x[:,:,:,:144],W,b)),V)
 d=torch.stack((d[:,0,:,:8],d[:,1,:,8:]),1)
 z=x[:,:,:,147:153]+d[:,:,:,:6]
 proc,sm=z.sigmoid().unbind(1)
 # Main model supplies unchanged generic blending gate for the two axis probabilities.
 g=x[:,0,:,158:159].sigmoid()
 full=torch.cat((sm[:,:,2:4]+proc[:,:,:2]*(proc[:,:,2:4]-sm[:,:,2:4]),
                 (z[:,1,:,4:]+g*(z[:,0,:,4:]-z[:,1,:,4:])).sigmoid()),-1)
 prob=torch.stack((full,sm[:,:,2:]),1)
 aux=(d[:,:,:,6:]*axis[:,None,None,:]).sum(3)
 return prob,aux
def fit(w,I,k,kind):
 train=np.flatnonzero((level==2)&(fold!=k))
 assert len(train)>0
 params=initial(w)
 opt=torch.optim.AdamW(params,lr=.002,weight_decay=.01)
 rng=np.random.default_rng(506)
 for step in range(360):
  i=rng.choice(train,size=24)
  pred,aux=predict(params,I[i],axis[i])
  net=pred[:,:,:,0]-pred[:,:,:,1]
  ce=F.binary_cross_entropy(pred[:,:,1:],target[i,None,1:].expand_as(pred[:,:,1:]),reduction='none')
  risk=ce[:,:,:,:2].mean(-1)+.5*ce[:,:,:,2:].mean(-1)+.5*(ce[:,:,:,2:]*axis[i,None,None,:]).sum(3)
  diff=net[:,:,1:]-relative[i,None,1:]
  err=diff.square().mean(-1)+(diff[:,:,2::2]-diff[:,:,1::2]).square().mean(-1)
  goal=(dense_goal if kind=='A' else sparse_goal)[i]
  truth=(relative if kind=='A' else confirmation)[i,1:]
  synergy=F.binary_cross_entropy_with_logits(aux[:,:,3::2],goal[:,None].expand(-1,2,-1),reduction='none').mean(-1)
  margin=truth[:,:,None]-truth[:,None,:]
  wit=torch.zeros_like(truth);wit[:,2::2]=(goal>0).float()
  weight=(margin>0).float()*(wit[:,:,None]+int(kind=='A'))
  advantage=net[:,:,1:,None]-net[:,:,None,1:]
  order=(weight[:,None]*F.relu(margin[:,None]-advantage).square()).sum((0,2,3))/weight.sum().clamp(min=1)
  loss=(risk.mean(2)+err+.25*synergy).mean(0)+order
  # Same 32-tape absolute net evidence for both aux recipes.
  loss=loss[0]+.5*loss[1]
  if arm!="r" or os.environ.get("CONFIG511","11_all")=="11_all":loss=loss+anchor_error(net[:,0,1:],relative[i,1:])+.5*anchor_error(net[:,1,1:],relative[i,1:])
  opt.zero_grad();loss.backward()
  torch.nn.utils.clip_grad_norm_(params,1.)
  opt.step()
 out={a:b.copy() for a,b in w.items()}
 with torch.no_grad():
  out['mix.2.weight'][128:]=params[0].numpy()
  out['mix.2.bias'][128:]=params[1].numpy()
  out['mix.4.weight'][:,128:]=params[2].numpy()
 out['private']=np.int8(1)
 return params,out

if __name__=='__main__':
 check('cv.finish')
 rows=[(g,t,k) for d,z in zip(raw('cv.plan'),raw('cv.grade'),strict=True)
       for k,(g,t) in enumerate(zip(d['menus'],z,strict=True)) if t is not None]
 fold=np.array([g['r']%4 for g,_,_ in rows]);level=np.array([l for _,_,l in rows])
 axis=torch.tensor([[g['v']['bit']&1,g['v']['bit']>>1] for g,_,_ in rows],dtype=torch.float32)
 bits=torch.tensor(np.stack([t[0] for _,t,_ in rows])).long();a=bits[:,:,:1]
 y=bits==3
 target=torch.stack(((a!=3)&y,(a==3)&~y,((a&1)>0)&((bits&1)==0),((a&2)>0)&((bits&2)==0)),-1).float().mean(1)
 relative=target[:,:,0]-target[:,:,1]
 confirmation=y[:,16:].float().mean(1);confirmation=confirmation-confirmation[:,:1]
 joint=torch.tensor(np.stack([t[2] for _,t,_ in rows]))
 dense_goal=joint.float().mean(1)
 sparse_goal=(joint[:,:16].any(1)&(confirmation[:,3::2]>0)).float()
 score={};data={};cache={}
 for arm in ('s','r','d'):
  w=load('base_'+arm+'2')
  I=torch.tensor(np.stack([views(w,g,arm) for g,t,l in rows]))
  cache[arm]=I
  for kind in 'AB':
   pred=np.zeros((len(rows),16,4),'f')
   for k in range(4):
    pars,_=fit(w,I,k,kind)
    with torch.no_grad():
     sel=fold==k
     pred[sel]=predict(pars,I[sel],axis[sel])[0][:,0].numpy()
   data[arm+kind]=pred
   top=1+(pred[:,1:,0]-pred[:,1:,1]).argmax(1)
   ix=np.arange(len(rows));hit=joint.any(1).numpy()[ix,(top-1)//2-1] & (top>=3)&(top%2==1)
   gain=((y[ix,:,top].int()-y[:,:,0].int()).sum(1)).numpy()
   vals=[[int(gain[level==l].sum()),int(hit[level==l].sum())] for l in range(3)]
   score[arm+kind]=vals
 dump('cv.pred',data)
 # One common recipe, chosen using only fixed-menu out-of-fold net, then strict hits.
 def key(k):return tuple(np.add(score['s'+k][0],score['r'+k][0]))
 chosen=read('../selection.json')['choice'] if os.environ.get('CONFIG511','11_all')!='11_all' else max('AB',key=key)
 print('CV',score,chosen,flush=True)
 results={};errors={}
 for arm in ('s','r','d'):
  w=load('base_'+arm+'2')
  params,out=fit(w,cache[arm],-1,chosen)
  results[arm]=out
  with torch.no_grad():
   p=predict(params,cache[arm][:32],axis[:32])[0][:,0].numpy()
   deployed=np.stack([prob(head(out,*visible(g,arm))[:,5:9]) for g,t,l in rows[:32]])
   errors[arm]=float(abs(p-deployed).max());assert errors[arm]<2e-5,errors
  np.savez(arm+'2.npz',**out)
 same=sum(int((v==results['r'][k]).sum()) for k,v in results['s'].items() if k not in ('temp','private'))
 put('selection.json',dict(score=score,choice=chosen,identical=same,updates_per_fit=360,gap=errors))
 seal('cv.fit',['cv.finish','cv.pred','selection.json','r2.npz','s2.npz','d2.npz'])
