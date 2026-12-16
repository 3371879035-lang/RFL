from pathlib import Path
import sys
D=Path(__file__).resolve().parent;OLD=D.parent/'pending_memory_v416';sys.path.insert(0,str(OLD))
from shared416 import *
from card416 import rec,entry
from exam416 import Lane,public as public416,selected as selected416
from scheduler416 import serial,encode_json,Registry
from actor416 import TestValue
def world(i,out,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];ex=5000000000 if wire else 0;c['starts'].update(practice=301141700000+ex,blind=302141700000+ex);c['seed']=41703071 if wire else 41719187
 S,lib,ip,e,l=ev.sameC((c,out/'capture'),i,None);md,_=front(i)
 return c,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def rand(i,k,w,wire,blind=False,salt=0):return np.random.default_rng(41793457+i*32175971+(k=='T')*14753+w*193283+int(wire)*93179+int(blind)*988741+salt)
def targets(r):
 p=[r['f']['pre'],r['f']['other']];b=r['base']
 return p if b==-1 else [b,next(j for j in p if j!=b)]
def menu(r):return list(dict.fromkeys(targets(r)+list(range(6))))
def observed(b,tr,hits,y):
 if not hits:a=[0]*8
 else:
  u=min(hits)+1
  if u>=min(len(b),len(tr)):a=[1]*8
  else:a=[int(np.sign(float(y1)-float(x)))+3 for x,y1 in zip(b[u][0][1:9],tr[u][0][1:9])]
 return a+[int(y[1])+2]
def actual(j,t,ids):
 z=trip(j,t,ids);b=j.E.visible[z['ids'][0]];z['event']={s:observed(b,j.E.visible[sid],z['fire'][s],z['y'][s]) for s,sid in z['ids'][2].items()};return z
def neutral(x):return np.asarray(x,dtype=np.float32)
def pack(r,cx,x,ps):
 tar=targets(r);probes=menu(r);q,a,b=r['q'],r['a'],r['b'];ys=[rec(r[key],j) for j,key in zip((q,a,b),('one','two','three'))]
 def norm(y):return np.r_[np.eye(4)[int(y[0])],y[1]/2,y[2:]]
 c0=np.array([[sum(s==j for s in (q,a,b)),sum(y[1] for s,y in zip((q,a,b),ys) if s==j)] for j in tar],int)
 root=neutral(np.r_[cx,x[q],x[a],x[b],x[tar[0]],x[tar[1]],*map(norm,ys),c0.flatten(),r['base']>=0])
 cov=lambda i,j:len(set(ps[i])&set(ps[j]))/len(set(ps[i])|set(ps[j]))
 X=neutral([np.r_[x[j],[j==s for s in (q,a,b,*tar)],[cov(j,s) for s in (q,a,b,*tar)]] for j in probes])
 return root,X,c0
def obs_marker(f,tag,*a):f.write(encode_json(['m',tag,*a])+'\n')

