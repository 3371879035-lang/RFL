"""Post-selection calibration; held-out training roots only."""
from core534 import *
from switch534 import nomination,typed
from ceiling534 import Graph,single
from mix534 import menu
from onpolicy534 import collect
import shutil
def actual(g):
 if 'arms' not in g:return None
 r=g['r'];law=native.schedule(r,'flow',1)[0]
 # Equal 16 programs and tape count; the fit uses only each frozen nominee and A.
 q=g['q']
 y=[];steps=0
 for t in range(801,833):
  graph=Graph(task(r,0,t,law))
  v=[single(graph,u) for u in q];steps+=sum(len(s[1]) for s in v)
  y.append([s[0] for s in v])
 return q,np.asarray(y,np.int8),steps
def fit(X,y):
 mu=X.mean(0);sd=X.std(0);sd[sd==0]=1
 Z=(X-mu)/sd
 w=np.linalg.solve(Z.T@Z+len(X)*.05*np.eye(X.shape[1]),Z.T@(y-y.mean()))/sd
 return np.r_[y.mean()-mu@w,w]
def train(rows,lab,prefix='',extended=False):
 ans={};checkpoints={}
 for key in ['r','s','r_summary','s_summary','d']+([a+b for a in 'rsd' for b in ('_none','_all')] if Path('rank.npz').exists() else []):
  data=[]
  for g,b in zip(rows,lab,strict=True):
   if key not in g['arms']:continue
   sel=g['arms'][key];q,y,_=b
   if prefix.startswith('plain'):
    sel=dict(sel,**{})
    sel.update(nomination(sel['out'],sel['q'],g['v']['bit']))
   j=q.index(sel['q'][sel['j']])
   data.append((g['r']%4,typed(sel['features']) if extended else sel['features'],np.mean(y[:,j]==3)-np.mean(y[:,0]==3)))
  fold,X,t=map(np.array,zip(*data));oof=t*0
  co=[]
  for k in range(4):
   ix=fold!=k;w=fit(X[ix],t[ix]);co.append(w)
   oof[~ix]=X[~ix]@w[1:]+w[0]
  ans[key]=np.stack(co);checkpoints[key]=dict(oof=oof,y=t)
 np.savez(prefix+'post.npz',**ans);dump(prefix+'oof.pkl',checkpoints)
if __name__=='__main__':
 check('post.lock')
 rows=collect('post')
 y=jobs(actual,rows);dump('post.grade',y)
 train(rows,y)
 Path('active').mkdir();shutil.copyfile('post.npz','active/post.npz');put('active/method.json',{k:'own' for k in 'rsd'})
 seal('post.finish',['post.open','post.grade','oof.pkl','post.npz'])
 print('post menus',sum(i is not None for i in y))
