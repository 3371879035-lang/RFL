"""Causal practice targets: left vs ordinary and completing vs stopping, priced for the reader who will use the receipts."""
from inquiry444 import *
PARTS=('rt','inc','y','valid','X','Z','an','levels','O','lc')
def loadnew(ph,keys=None):
 meta=rd(N/ph/'done.json');rs=[]
 for s in meta['shards']:
  p=N/ph/f"data_{s['i']}.npz";assert dig(p)==s['sha']
  with np.load(p) as ff:rs.append({k:ff[k] for k in (keys or ff.files)})
 return {k:np.concatenate([r[k] for r in rs]) for k in rs[0]}
def net(pr,Y,I):
 # routes (case,law,repeat,4); every selected policy has its own independent complete confirmation bill.
 n=np.arange(len(I))[:,None,None];b=np.arange(2)[None,:,None];v=Y[n,b,pr[...,0]]-Y[n,b,I[:,None,None]];return v*(1-pr[...,1]/B)
def predict_head(model,x,a):
 k=model['k']
 if k=='analytic':return np.asarray(a)
 if k!='ridge':return np.zeros(np.shape(a))+model['b']
 return model['b']+((x-np.asarray(model['xm']))/np.asarray(model['sd']))@np.asarray(model['coef'])
def head(X,y,anal,w,t,v):
 x=X[t];z=y[t];wt=w[t]/w[t].sum();xx=wt@x;sd=np.sqrt(wt@(x-xx)**2);sd[sd<1e-8]=1.;D=(x-xx)/sd;m=wt@z;A=D.T@(wt[:,None]*D);b=D.T@(wt*(z-m))
 models=[dict(k='never',b=-1.),dict(k='always',b=1.),dict(k='analytic'),dict(k='mean',b=m)]
 for l in (.1,1.,10.):models.append(dict(k='ridge',lambda_=l,b=m,coef=np.linalg.solve(A+l*np.eye(len(xx)),b),xm=xx,sd=sd))
 ev=[];p=w[v]/w[v].sum();zt=y[v]
 for j,mod in enumerate(models):
  h=predict_head(mod,X[v],anal[v]);take=h>0;ev.append(dict(j=j,kind=mod['k'],mean_delta=float(p@(take*zt)),rate=float(p@take),visits=int(take.sum()),target_mean=float(p@zt)))
 j=max(range(len(ev)),key=lambda j:(round(ev[j]['mean_delta'],14),-round(ev[j]['rate'],14),-j));return dict(model=models[j],selected=j,training_mean=m,validation=ev,counts=[int(t.sum()),int(v.sum())])
def learner(d,reader,small=False):
 nm=d['rt'];nn=len(nm);rt=np.repeat(nm,4);roots,iv,ct=np.unique(nm,return_inverse=True,return_counts=True);w=np.repeat(1/ct[iv],4);valid=d['valid'].ravel();fold=np.array([hh('g444:'+str(r))%10 for r in rt]);dose=np.array([hh('dose444:'+str(r))%4==0 for r in rt]) if small else np.ones(len(rt),bool);go=valid&dose
 fit2=go&(fold<=3);val2=go&(fold>=4)&(fold<=5);fit1=go&(fold>=6)&(fold<=8);val1=go&(fold==9)
 # The deliberately miswired learner has the exact same prospective features as reader 0; only realized training routes are those of a reader who ignores evidence.
 fr=0 if reader==2 else reader;X=d['X'][...,fr,:].reshape(nn*4,-1);Z=np.c_[d['Z'][...,fr,:].reshape(nn*4,-1),d['lc'].ravel()/B];an=d['an'][...,fr,:].reshape(nn*4,5);Y=d['y'].mean(2);I=d['inc'];O=net(d['O'],Y,I).ravel()
 left=net(d['levels'][...,reader,0,:],Y,I).ravel();full=net(d['levels'][...,reader,1,:],Y,I).ravel();s=d['s'].ravel();an2=an[np.arange(nn*4),3+np.maximum(0,s)]
 second=head(Z,full-left,an2,w,fit2,val2);later=predict_head(second['model'],Z,an2)>0;target=np.where(later,full,left)-O
 first=head(X,target,an[:,2],w,fit1,val1);once=head(X,full-O,an[:,1],w,fit1,val1);sets=[fit2,val2,fit1,val1];return dict(first=first,second=second,once=once,reader=reader,feature_reader=fr,dose='quarter' if small else 'full',valid_visits=int(go.sum()),roots_by_stage=[len(np.unique(rt[h])) for h in sets],visits_by_stage=[int(h.sum()) for h in sets],fit2_fit1_intersection=len(set(rt[(fit2|val2)])&set(rt[(fit1|val1)])))
class Policy:
 def __init__(self):self.weights=rd(N/'fit'/'lock.json')['models']
 def first(self,key,x,an,once=False):return float(predict_head(self.weights[key]['once' if once else 'first']['model'],x,an[1 if once else 2]))
 def second(self,key,z,a):return float(predict_head(self.weights[key]['second']['model'],z,a))
def main():
 o=N/'fit';o.mkdir();tt=time.time();d=loadnew('practice',(*PARTS,'s'));models={};summ={}
 for n,j,small in [('full0',0,False),('full1',1,False),('full2',2,False),('quarter0',0,True)]:
  m=learner(d,j,small);models[n]=m;summ[n]={k:[m[k]['selected'],m[k]['validation'][m[k]['selected']]['rate'],m[k]['validation'][m[k]['selected']]['mean_delta']] for k in ('first','second','once')}
 out=dict(utc=time.time(),seconds=time.time()-tt,models=models,summary=summ,practice=dig(N/'practice'/'done.json'),design=dig(N/'FIT.md'),code=dig(Path(__file__)));wr(o/'lock.json',out);print(enc(summ),flush=True)
if __name__=='__main__':main()
