import sys,os,json,hashlib,random
from pathlib import Path
HERE=Path(__file__).resolve().parent;sys.dont_write_bytecode=True
sys.path.insert(0,str(HERE.parent/'multi_rule_rfl_v463'))
import arena463 as old
from arena463 import np,w,spec,schedule,roll,symbol,context,js,dig,oracle
SPLITS={'grammar':(1610,36),'screen':(1620,28),'select':(1630,40),'cover':(1640,40),'train':(1650,64),'voi_fit':(1660,96),'wire':(1670,4),'voi_check':(1680,64),'formal_causal':(1690,256),'formal_flow':(1700,160)}
def roots(s):
 a,n=SPLITS[s];return list(range(a*10**12,a*10**12+n))
def put(n,v):
 with (HERE/n).open('x',encoding='utf8') as f:f.write(js(v))
def rd(n):return json.loads((HERE/n).read_bytes())
def sha(n):return hashlib.sha256((HERE/n).read_bytes()).hexdigest()
def role(r,K):
 # Independent stratified rotation across the learned nonempty policies; NO conditioning on laws/results.
 base=(r//10**12)*10**12;block,pos=divmod(r-base,K-1)
 a=list(range(1,K));random.Random(w.seed('465/incumbent',base,block)).shuffle(a);return a[pos]
def obsrole(r,e,z,first,rules,full=False):
 if not first:return old.obs(r,e,z,False)
 a=role(r,len(rules));steps=0
 for t in range(96):
  v=roll(r,e,1000+t,z,rules[a],full=full);steps+=len(v['state'])
  if v['bit']!=3:break
 return dict(frame=v['state'][0],failure=v,admission_jobs=t+1,admission_steps=steps)
def policy_map(r,K):
 a=list(range(K));random.Random(w.seed('465/handles',r)).shuffle(a);return a # local handle -> canonical

