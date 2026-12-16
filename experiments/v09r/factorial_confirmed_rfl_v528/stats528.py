"""Stage-sealed audit; stdlib, NumPy, SciPy only. No learner/physics imports."""
from pathlib import Path
import json,pickle,hashlib,sys
import numpy as np
from scipy.stats import t
def read(f):return json.loads(Path(f).read_bytes())
def raw(f):return pickle.loads(Path(f).read_bytes())
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def save(f,r):
 s=json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False,default=lambda x:x.tolist())
 if Path(f).exists():assert read(f)==json.loads(s)
 else:Path(f).open('x',encoding='utf8').write(s)
def check(f):
 d=read(f)
 for k,v in d['files'].items():assert sha(k)==v,k
 return d['time']
def chain(tag):
 names=[tag+'.lock' if tag in ('cv','summary') else 'lock'+('Scope' if tag=='S' else tag)+'.json',tag+'.seal',tag+'.open',tag+'.finish']
 a,b,c=map(check,(names[0],names[1],names[3]));op=read(names[2])
 assert a<b<=op['time']<c and op['seal']==sha(names[1])
 return {f:sha(f) for f in names}
def ci(values,m=1):
 x=np.asarray(values,dtype=float);n=len(x);assert n>=2
 s=x.std(ddof=1);q=t.ppf(1-.025/m,n-1)*s/np.sqrt(n)
 return dict(n=n,mean=x.mean(),sd=s,lo=x.mean()-q,hi=x.mean()+q)
def center(x):return x-x.mean(-1,keepdims=True)
