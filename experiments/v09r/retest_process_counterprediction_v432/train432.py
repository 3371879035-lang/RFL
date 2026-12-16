from data432 import parts
from model432 import *
import torch
from torch import nn
import torch.nn.functional as fn
class Learner432(nn.Module):
 def __init__(self,n):
  super().__init__();self.a=nn.Linear(n,80);self.b=nn.Linear(80,64);self.j=nn.Linear(64,10);self.d=nn.Linear(71,64);self.o=nn.Linear(64,96)
 def forward(self,x,z,h):
  v=self.b(self.a(x).relu()).relu();inp=torch.cat((v,fn.one_hot(z,5),fn.one_hot(h,2)),1);return self.j(v),self.o(self.d(inp).relu()).reshape(-1,24,4)
def innovations(model,mt,X,M,base):
 ids,st,t,orient,z,y0,y1,H,oldj=mt.T;zp=z+2;pi=[];ells=[];choice=[];vis=[]
 for lo in range(0,len(X),256):
  sl=slice(lo,lo+256);J,L=model.prob(X[sl]);js=information(J,L).argmax(1);ix=np.arange(len(js));zh=zp[sl];ph=J[ix,zh,1]/J[ix,zh].sum(1);m=M[sl][ix,js];arr=L[ix,zh,:,js,:];den=arr[:,:,:3].sum(2);cat=arr[ix,:,m]/den;ell=np.where(m==3,0,np.log(cat[:,1]/cat[:,0]));pi.extend(ph);ells.extend(ell);choice.extend(js);vis.extend(m!=3)
 prior=np.array(pi);lr=np.array(ells);val=pred(base,with_extra(X,z));return prior,lr,val,gain_features(X,z,prior,val),np.asarray(vis),np.array(choice)
def main():
 out=P32/'fit';out.mkdir();tm=time.monotonic();mt,X,M=parts('D');mc,xc,Mc=parts('C');ids,st,t,s,z,y0,y1,H,jo=mt.T;tr=fold(ids,4)!=0;cl=~tr;assert not np.intersect1d(ids[tr],ids[cl]).size and not np.intersect1d(ids,mc[:,0]).size;w=weights(ids[tr],st[tr]);Y=(y0+y1)/16;base=fit_head(with_extra(X[tr],z[tr]),Y[tr],ids[tr],st[tr]);inputs=X[tr];mu=(w@inputs).astype('float32');sd=np.sqrt(w@((inputs-mu)**2)).clip(.01).astype('float32')
 torch.manual_seed(432117);torch.set_num_threads(4);rng=np.random.default_rng(432117);xx=torch.from_numpy(((inputs-mu)/sd).astype('float32'));hh=torch.tensor(H[tr]);zz=torch.tensor(z[tr]+2);mm=torch.tensor(M[tr].astype('int64'));ww=torch.tensor((w*len(w)).astype('float32'));learner=Learner432(X.shape[1]);opt=torch.optim.AdamW(learner.parameters(),lr=.0015,weight_decay=.001);curve=[]
 for ep in range(24):
  tot=np.zeros(2)
  for ba in np.array_split(rng.permutation(len(xx)),(len(xx)+255)//256):
   i=torch.from_numpy(ba);j,l=learner(xx[i],zz[i],hh[i]);a=(ww[i]*fn.cross_entropy(j,zz[i]*2+hh[i],reduction='none')).mean();b=(ww[i]*fn.cross_entropy(l.transpose(1,2),mm[i],reduction='none').mean(1)).mean();loss=a+b;opt.zero_grad();loss.backward();opt.step();tot+=len(i)*np.array([a.item(),b.item()])
  curve.append((tot/len(xx)).tolist());print(ep+1,curve[-1],flush=True)
 pkg={'mu':mu,'sd':sd}
 for nm,m in [('0',learner.a),('1',learner.b),('j',learner.j),('d',learner.d),('o',learner.o)]:pkg['w'+nm]=m.weight.detach().numpy().T;pkg['b'+nm]=m.bias.detach().numpy()
 np.savez_compressed(out/'net.npz',**pkg);model=ProcessNet();j0,l0=learner(xx[:48],zz[:48],hh[:48]);J,L=model.prob(inputs[:48]);ix=np.arange(len(J));er=max(float(np.max(abs(j0.detach().softmax(-1).numpy()-J.reshape(-1,10)))),float(np.max(abs(l0.detach().softmax(-1).numpy()-L[ix,zz[:48].numpy(),hh[:48].numpy()]))));assert er<2e-5
 prior,ell,baseval,f,vis,jj=innovations(model,mt[cl],X[cl],M[cl],base);logit=np.log(prior/(1-prior));w=weights(ids[cl],st[cl]);hhc=H[cl]
 def grad(b):return float(w@(ell*(sigmoid(logit+b*ell)-hhc))+.02*b)
 if grad(0)>=0:scale=0.
 else:
  hi=1.;lo=0.
  while grad(hi)<0:hi*=2
  for _ in range(56):
   md=(lo+hi)/2
   if grad(md)<0:lo=md
   else:hi=md
  scale=(lo+hi)/2
 pp=sigmoid(logit+scale*ell);dx=pp-prior;dx[ell==0]=0
 D=dx[:,None]*f;sd2=np.sqrt(w@(D**2));sd2=np.where(sd2>1e-9,sd2,1.);D/=sd2;v=np.linalg.solve(D.T@(w[:,None]*D)+.25*np.eye(D.shape[1]),D.T@(w*(Y[cl]-baseval)))
 def score(mt,x,m,pre,lr,bv,f,vv,j):
  ii,st,_,_,z,ya,yb,H,_=mt.T;y=(ya+yb)/16;pw=sigmoid(np.log(pre/(1-pre))+scale*lr);pw[lr==0]=pre[lr==0];val=bv+(pw-pre)*(f@(v/sd2));w=weights(ii,st);ll=np.where(H,np.log(pw/pre),np.log((1-pw)/(1-pre)));return dict(roots=len(np.unique(ii)),primary_roots=len(np.unique(ii[st==1])),rows=len(ii),visible=int(vv.sum()),chosen=np.bincount(j,minlength=24).tolist(),h_log_gain_root_strata_weighted=float(w@ll),changed=int(((bv>0)!=(val>0)).sum()),decision_gain_weighted=float(w@(((val>0).astype(int)-(bv>0).astype(int))*y)))
 diag={'D_cal':score(mt[cl],X[cl],M[cl],prior,ell,baseval,f,vis,jj),'C_external':score(mc,xc,Mc,*innovations(model,mc,xc,Mc,base))}
 paths=[P32/'data'/'bound.json',P32/'data'/'prototypes.json',P31/'fit'/'model.json',P30/'cal'/'fit.json',P29/'fit'/'model.json'];names=['PROTOCOL.md','MODEL.md','shared432.py','data432.py','model432.py','train432.py']
 m=dict(complete=True,net=sha(out/'net.npz'),base=base,temperature=scale,bridge=v.tolist(),bridge_scale=sd2.tolist(),train_roots=len(np.unique(ids[tr])),train_rows=int(tr.sum()),train_primary_roots=len(np.unique(ids[tr&(st==1)])),train_root_overlap_cal_C=0,epochs=24,net_parameters=sum(p.numel() for p in learner.parameters()),schema='ctx431 then public embedding; z/H conditional arguments',loss=curve,diagnostics=diag,num_export_error=er,seconds=time.monotonic()-tm,code={n:sha(P32/n) for n in names},parents={str(p):sha(p) for p in paths});dump(out/'model.json',m);print('frozen',scale,diag,flush=True)
if __name__=='__main__':main()
