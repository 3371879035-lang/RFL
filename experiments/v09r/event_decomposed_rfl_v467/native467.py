from pathlib import Path
import os,sys,random,hashlib,json,itertools
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'multi_rule_rfl_v463'))
import arena463 as n
import numpy as np
w=n.w;js=n.js;dig=n.dig
SPLITS={'wire':(1910,4),'short':(1920,50000),'probe':(1930,4096),'train':(1940,250000),'mech':(1950,384),'speed':(1960,128),'prior':(1970,256)}
def roots(s):
 a,k=SPLITS[s];return range(a*10**12,a*10**12+k)
def put(f,x):
 with (D/f).open('x',encoding='utf8') as o:o.write(js(x))
def rd(f):return json.loads((D/f).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def rng(*x):return random.Random(w.seed('467',*x))
def spec(r,e,t,law):return n.spec(r,e,t,law)
# Clause = requested action, public coordinate [0:8], copied integer value, destination, repeat flag.
def run(s,r,pg=(),full=False,cap=14):
 e=w.Port(*w.args(s,r),when=-1) if full else w.v.Session(s,w.v.Identity(),None)
 frames=[];rq=[];sub=[];exe=[];hits=[[] for _ in pg]
 while e.live and len(rq)<cap:
  if full:x,q=e.public()
  else:f,_=e.inspect();x,q=f.x,f.base
  a=q;t=len(rq)
  for j,(src,ax,v,b,repeat) in enumerate(pg):
   if (repeat or not hits[j]) and q==src and x[ax+1]==v:
    a=b;hits[j].append(t);break
  if full:e.when=t;e.move=a if a!=q else None
  else:e.override=(t,a) if a!=q else None
  e.step();frames.append(list(x[1:9]));rq.append(q);sub.append(a);exe.append(e.trace[-1].at.action)
 return dict(state=frames,request=rq,submitted=sub,executed=exe,hits=hits,bit=None if e.live else int(e.finish().result))
def firstloss(v,mask):return next((t for t,x in enumerate(v['state']) if not x[-1]&mask),None)
def labels(v):
 def win(m):
  t=firstloss(v,m);return 3 if t is None else min(t//5,2)
 return [win(2),win(1),int(v['bit']==3)]
def repaired(v,p):
 # Receipt-level directional evidence, requiring a genuinely observed nonterminal event at baseline.
 return [m for m in (2,1) if v['bit']==0 and firstloss(v,m) is not None and p['bit']==m]
def atoms(v):
 tab={}
 for t,(x,q) in enumerate(zip(v['state'],v['request'])):
  for j,y in enumerate(x):
   for b in range(4):
    if b==q:continue
    for rep in (0,1):tab.setdefault((q,j,y,b,rep),t)
 return tab
def absolute(pg):return tuple(tuple(c) for c in pg)
def proposals(v,pg):
 # A small executable grammar, materialized anew from THIS public trajectory, including keeping/removing.
 pg=absolute(pg);tab=atoms(v);ans={pg:(0,-1)}
 for j in range(len(pg)):ans.setdefault(pg[:j]+pg[j+1:],(1,-1))
 for c,t in tab.items():
  if c in pg:continue
  if len(pg)<2:ans.setdefault(pg+(c,),(2,t))
  for j in range(len(pg)):
   ans.setdefault(pg[:j]+(c,)+pg[j+1:],(3,t))
 return ans
def sample(tab,k,g):
 items=list(tab);return g.sample(items,min(k,len(items)))
def upstream(pg,p2,z):
 if len(pg)!=1 or len(p2)!=2 or p2[0]!=pg[0]:return False
 h=z['hits'];return bool(h[0] and h[1] and h[1][0]<h[0][0])
def chain(s,r,p,q,full=False):
 old,a,b,ab=[run(s,r,g,full) for g in [(),p,(q[-1],),q]]
 return dict(bits=[v['bit'] for v in (old,a,b,ab)],events=[labels(v) for v in (old,a,b,ab)],hits=ab['hits'],
     hit=bool(repaired(old,a) and b['bit']!=3 and ab['bit']==3 and upstream(p,q,ab)),steps=sum(len(v['state']) for v in (old,a,b,ab)))
