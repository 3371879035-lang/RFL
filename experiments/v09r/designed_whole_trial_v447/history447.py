"""Negative design control only. Everything in the donor reservoir is an experienced pre-trial observation, never its future result."""
from world447 import ROOT,rd,dig,np,hh
def export(p):
 o=ROOT/'practice';rows=[]
 for s in rd(o/'done.json')['shards']:
  fn=o/f"data_{s['i']}.npz";assert dig(fn)==s['npz']
  with np.load(fn) as f:
   ids=f['rt'];use=np.array([hh('fit447:'+str(k))%5!=0 for k in ids]);rows.append({k:f[k][use] for k in ('rt','k','inc','V','F')});rows[-1]['tail']=f['X'][use,-78:]
 np.savez_compressed(p,**{k:np.concatenate([v[k] for v in rows]) for k in rows[0]})
class Archive:
 def __init__(self,fn):
  with np.load(fn) as f:self.z=dict(f)
  self.by={}
  for j,key in enumerate(zip(*(self.z[k] for k in ('k','inc','V','F')))):self.by.setdefault(tuple(map(int,key)),[]).append(j)
 def alternatives(self,k,v):return self.by.get((k,v['inc'],v['V'],v['F']),[])
 def apply(self,j,x):
  z=x.copy();z[-78:]=self.z['tail'][j];return z
