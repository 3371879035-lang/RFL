"""Only public local contrasts for a one-request conditional transplant or removal."""
import numpy as np
from process403 import SENSORS


MODES=('factual','same_scalar','structural','first','last','random','no_confirm','whole_j_only')
def val(rr,obs_t,dim):
 return None if len(rr['tr'])<=obs_t else int(rr['tr'][obs_t][0][dim])
def find_steps(orig,alt,t):
 return [u for u in range(4,min(t,len(orig['sub']),len(alt['sub']))) if orig['sub'][u]!=alt['sub'][u]]
def physical(a,b):
 return 0 if a is None or b is None else 2+int(a>b)-int(a<b)
def evidence(states,sg):
 o,j,s,n=states
 return np.array([physical(j,o),physical(s,o),physical(j,n)],int)
def joint(states,sg):return int(np.all(evidence(states,sg)==sg))
def fx(z0,zj,t,dim,sg,u,steps,goal,dy,pre,post):
 tr=[z0['tr'],zj['tr']];a,b=[q['sub'][u] for q in (z0,zj)];j=SENSORS.tolist().index(dim)
 st=np.r_[1.,t/14,u/14,(t-u)/10,len(steps)/10,steps.index(u)/max(1,len(steps)-1),u==4,goal==1,np.eye(4)[a],np.eye(4)[b],np.eye(5)[j],sg==3,dy,dy==0]
 def obs(seq,tm):return np.r_[np.arcsinh(np.asarray(seq[tm][0])[SENSORS])/3,1.] if tm<len(seq) else np.zeros(6)
 f=[]
 for tm in (u,u+1,t):
  l,r=obs(tr[0],tm),obs(tr[1],tm);f.extend(np.r_[l,r-l])
 return st.astype('f'),np.r_[st,pre,post,f].astype('f')
def readout(feat,measure,sg,rich):
 y=np.asarray(measure['Y']);delta=y[1:]-y[0];status=evidence(measure['S'],sg)
 base=np.r_[feat,delta,delta==0]
 return np.r_[base,np.eye(4)[status].ravel(),status==sg,float(np.all(status==sg))] if rich else base
def weights(X,Y,w,r=3.):
 X=np.array(X);Y=np.array(Y);w=np.array(w);return np.linalg.solve(X.T@(w[:,None]*X)+r*np.eye(X.shape[1]),X.T@(w[:,None]*Y) if Y.ndim>1 else X.T@(w*Y))
class Skill:
 def __init__(self,old,fw,sw,alpha=None):self.old=old;self.fw=fw;self.sw=sw;self.alpha={} if alpha is None else alpha
 def issue(self,rows,draw):
  score={k:np.array([np.r_[1,z[f]]@be for z in rows]) for k,f,be in [('structural','xs',self.old[0]),('factual','xf',self.old[1])]};best=int(score['factual'].argmax())
  return dict(factual=best,same_scalar=best,structural=int(score['structural'].argmax()),first=0,last=len(rows)-1,random=int(draw),no_confirm=best,whole_j_only=best),score
 def nominate(self,n,z,sg):
  rich=n not in ('same_scalar','structural');f=readout(np.asarray(z['xf' if rich else 'xs']),z['tests'][0],sg,rich);v=np.r_[1,f]@(self.fw if rich else self.sw);p=1 if n=='whole_j_only' else 1+int(np.argmax(v));return p,float(v[p-1])
 def keep(self,n,pred,dy,p):
  mix=0. if n=='no_confirm' else self.alpha['scalar' if n in ('same_scalar','structural') else 'rich'];post=pred+mix*(dy-pred);return (int(p) if post>0 else 0),post

