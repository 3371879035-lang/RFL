"""Single optional learned arbitration head. Uses only pre-action public forecasts and own issued receipt."""
import numpy as np
from reader410 import H,sym
def view(dec,opts):
 c=dec.noms['cross'];s=dec.noms['self'];q=dec.q;ii=np.arange(60);opt=np.asarray(opts,int);C,S=opt[c],opt[s]
 fc=dec.scores['cross'];fs=dec.scores['self'];dc=8*(fc[ii,c]-fc[ii,s]);ds=8*(fs[ii,c]-fs[ii,s])
 time=(C[:,0]-S[:,0])/16;hh=H;old=8*(dec.v[c]-dec.v[s]);df=dc-ds
 F=np.column_stack((np.ones(60),dc,ds,old,df,c==q,s==q,C[:,1]==S[:,1],C[:,2]==S[:,2],time,abs(time),hh,df[:,None]*hh,dc*(c==q),ds*(s==q)))
 F[c==s]=0
 return F
def table(dec,opts,weights):
 x=view(dec,opts);c=dec.noms['cross'];s=dec.noms['self'];return x@weights,np.where(x@weights>0,c,s)
class Router:
 def __init__(self,filename):
  with np.load(filename,allow_pickle=False) as f:self.weights={k:f[k] for k in ('mixed','live','rotated')};self.constant=bool(f['mean']>0)
 def plans(self,dec,opts):
  c=dec.noms['cross'];s=dec.noms['self'];x=view(dec,opts)
  return {**{k:np.where(x@w>0,c,s) for k,w in self.weights.items()},'constant':c if self.constant else s,
         'cross':c,'self':s,'common':dec.noms['common'],'direct3':dec.noms['direct3'],'cross_two':c,'self_two':s}
def retained(role,q,a,probe_u,u1,u2):
 return a if (u1+u2+(probe_u if a==q and role not in ('cross_two','self_two') else 0))>0 else -1

