"""Simulator-free actor. Receives numerical public vectors, not environment or future labels."""
import numpy as np
ARMS=('active','no_read','uniform','local_only','context_only','v411')
def category(v):
 c,u,g=v
 return 4 if g>0 else 5 if g<0 else 2 if u>0 else 3 if u<0 else int(c==3)
def features(base,opt,g,q,s,o,v):
 a=np.asarray(opt);j=np.arange(len(a))
 def part(h,y):
  return np.column_stack((j==h,a[:,1]==a[h,1],a[:,2]==a[h,2],(a[:,0]-a[h,0])/16,
    np.tile(np.r_[np.eye(4)[int(y[0])],y[1:]],(len(a),1))))
 x=np.column_stack((base[:,:45],part(q,o),part(s,v)))
 key=np.column_stack((np.full(len(a),int(g)),a))
 return key,x
def five(p):
 q=np.r_[p[0]+p[1],p[2:]];return q/q.sum()
def post(pg,pc):return pc/(pg+pc)
def info(pg,pc,dg,dc):
 pg=pg/pg.sum();pc=pc/pc.sum();mix=(pg+pc)/2;mass=(pg*dg+pc*dc)/2
 ev=float(np.maximum(0.,-mass if dg+dc>=0 else mass).sum())
 js=float((pg@np.log(pg/mix)+pc@np.log(pc/mix))*.5)
 return max(0.,ev),js
class Actor:
 def __init__(self,path):
  with np.load(path,allow_pickle=False) as f:self.d={k:f[k] for k in f.files}
  self.table={tuple(k):v for k,v in zip(self.d['key'],self.d['law'])};self.back={tuple(k):v for k,v in zip(self.d['backkey'],self.d['backlaw'])}
 def predict(self,keys,x):
  d=self.d;gs=np.stack([self.table.get(tuple(k),self.back.get(tuple(k[[0,2,3]]),d['prior'])) for k in keys])
  z=(x-d['mean'])/d['std'];z=np.tanh(z@d['w0']+d['b0']);z=np.tanh(z@d['w1']+d['b1']);z=z@d['w2']+d['b2']
  lg=np.log(gs[:,:6])+z[:,:6];ex=np.exp(lg-lg.max(1,keepdims=True));cs=np.column_stack((ex/ex.sum(1,keepdims=True),gs[:,6]+z[:,6]/100.))
  gs=gs.copy();gs[:,:6]/=gs[:,:6].sum(1,keepdims=True);cs[:,:6]/=cs[:,:6].sum(1,keepdims=True);return gs,cs
def plan(qs,target,b,rand):
 # qs holds (root, j, global, conditional), all observed *before* any candidate third test
 _,tj,g,c=target;dg=float(g[tj,6]-g[b,6]);dc=float(c[tj,6]-c[b,6])
 rows=[]
 for _,j,a,z in qs:
  pg,pc=five(a[j,:6]),five(z[j,:6]);ev,js=info(pg,pc,dg,dc)
  rows.append([ev,js,float((a[j,1]+z[j,1])/2)])
 # Discount only roundoff at 1e-14 in a computed tie, not low information.
 ac=max(range(len(rows)),key=lambda m:(round(rows[m][0],14),rows[m][1]))
 lo=max(range(len(rows)),key=lambda m:rows[m][2]);idx=dict(active=ac,no_read=ac,context_only=ac,uniform=rand,local_only=lo)
 return dict(indices=idx,dg=dg,dc=dc,criteria=rows)
def decision(dg,dc,w):return (1-w)*dg+w*dc>0

