from pathlib import Path
import numpy as np,itertools,hashlib,json
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
 with p.open('x',encoding='utf8') as f:json.dump(obj,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def read(p):return json.loads(p.read_bytes())
# Each endpoint is intrusive loss, neutral, or gaining a goal without losing protected abilities.
VEC=np.array(sorted(set(tuple(v for e in (a,b) for v in (int(e==1)-int(o==1),int(e==-1)-int(o==-1))) for o,a,b in itertools.product((-1,0,1),repeat=3))),int);NY=len(VEC);LUT={tuple(v):i for i,v in enumerate(VEC)};SWAP=np.array([LUT[tuple(v[[2,3,0,1]])] for v in VEC]);FOLD=lambda n:int.from_bytes(hashlib.blake2s(str(int(n)).encode(),digest_size=4).digest(),'little')%5
BASE=20;ARM=13
def descriptor(tr,sub,b,g,rules):
 # Input: only controller-legible BASE trajectory, its public terminal, and the candidate clauses.
 ob=np.array([v[0][1:9] for v in tr],dtype=float);h=[len(tr)/20.,float(bool(b&g)),float(bool(b&(3^g))),float(b==0),*np.tanh(ob[-1]/4),*np.tanh(ob.mean(0)/4)];a=[]
 for rule in rules:
  hits=[(t,s,d) for t,s,d in rule if t<len(sub) and sub[t]==s and d!=s]
  if hits:
   t,s,d=hits[0];a.extend([len(rule)/2,len(hits)/2,t/20.,s/3.,d/3.,*np.tanh(ob[t]/4)])
  else:a.extend([len(rule)/2,0.,0.,0.,0.,*np.zeros(8)])
 return np.array(h+a,'f4')
def orientation(s,q):
 if q:return s[...,list(range(BASE))+list(range(BASE+ARM,BASE+2*ARM))+list(range(BASE,BASE+ARM))]
 return s
def proc(bt,bs,vt,vs):
 u=next((t for t,(a,b) in enumerate(zip(bs,vs)) if a!=b),None)
 if u is None:return 0
 right=min(len(bt),len(vt),u+3)
 if right<=u+1:return 3
 return 2 if any(bt[t][0][1:9]!=vt[t][0][1:9] for t in range(u+1,right)) else 1
def ycode(gg,cc):return LUT[(int(gg[0]),int(cc[0]),int(gg[1]),int(cc[1]))]
def normexp(x):
 e=np.exp(x-x.max(axis=-1,keepdims=True));return e/e.sum(-1,keepdims=True)
