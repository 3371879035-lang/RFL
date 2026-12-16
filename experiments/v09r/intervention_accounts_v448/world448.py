from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/'designed_whole_trial_v447';sys.path.insert(0,str(PREV))
import world447 as old
from world447 import e,rd,wr,dig,enc,np,time,json,gzip,Counter,ProcessPoolExecutor,hh
from itertools import combinations
P=list(combinations(range(4),2));EDGE=[P.index(t) for t in [(0,1),(2,3),(0,2),(1,3)]];LAG=(1,2,4);NCH=8;J=48;T=6
START={'discover':5100448000000,'active_a':5220448000000,'active_b':5340448000000,'field':5460448000000}
WINS=dict(discover=14,active_a=8,active_b=8,field=7);SEED=44841209
def desc(c):return int(c)//24,LAG[(int(c)%24)//8],int(c)%8+1
def relevant(q):
 a,b=P[q];slots=[i for i in (0,1) if (a^b)&(1<<i)]
 return [c for c in range(J) if c//24 in slots]
def cases(i,part,out,ct):
 phase='blind' if part=='field' else 'practice' if part=='discover' else 'trial'
 cfg=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];cfg['seed']=SEED;cfg['starts'][phase]=START[part];S,lib,ip,early,late=e.old.ev.sameC((cfg,out/'world'),i,None)
 agents={k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:e.old.ev.oldmodel(i,k) for k in 'UT'}
 for w in range(WINS[part]):
  z0=S.panel(phase,w,84)[0]
  for k in 'UT':
   z=z0[k];ref=e.old.ev.V.public_rule(z,lib[k],ip[k])[0];args=(S,cfg,k,z,ref,phase,w,early[k],late[k],e.Null());orig=e.Quiet(*args);tw=[old.Lab447(p,*args) for p in old.P0];rng=np.random.default_rng(SEED+i*96293+w*491+int(k=='T')*1223+list(START).index(part)*2473)
   for idx in rng.permutation(np.flatnonzero(z['reach']))[:20]:
    h=int(idx);r,p=e.old.ordinary(orig,agents[k],z,h,prev[k],rng);ct['arrivals']+=1;ct['failed']+=int(r['failed'])
    if p is None:continue
    bo,ep=p;a,*others=[tuple(map(int,v)) for v in r['opts']];b=next((v for v in others if v[0]!=a[0]),None)
    if b is None:continue
    rules=sorted((a,b));j=e.Case(orig,r,ep,rules);ties=[];cy=[]
    for t in (0,1):
     ff,rr=j.obs(t,(0,3));ties.append([rr[0]['bit'],rr[3]['bit'],ff['bit']]);cy.append(j.confirm(t,3))
    ct['two_legal']+=1
    if np.all(e.nn(np.asarray(cy))==0):
     ct['enrolled']+=1;src=dict(i=i,k=k,w=w,h=h,root=int(r['rt']),g=r['g'],r=rules,ties=ties,original=e.reduced(bo),x=e.packx(bo,rules,r['g'],ties).tolist());yield src,[e.Case(b0,r,ep,rules) for b0 in tw]
    for b0 in (orig,*tw):old.clear(b0)
    for b0 in tw:b0.ctrl447.clear()
def obs(j,t,acts):
 f,c=j.obs(t,tuple(sorted(set(map(int,acts)))));return dict(t=t,ref=f,ctrl={i:c[i] for i in sorted(set(map(int,acts)))})
def costs(p):return p['ref']['steps']+sum(len(v['sub']) for v in p['ctrl'].values())
def effect(p,g):return {int(k):old.effect(c['bit'],p['ref']['bit'],g) for k,c in p['ctrl'].items()}
def states(ctrl,rules):
 tr=ctrl['tr'];v=np.zeros((6,8),'i2');live=np.zeros(6,bool)
 for ix,t in enumerate([int(u[0])+l for u in rules for l in LAG]):
  if t<len(tr):v[ix]=tr[t][0][1:9];live[ix]=True
 return v,live
def witness(p,rules,g,qs):
 ctr={int(k):v for k,v in p['ctrl'].items()};st={k:states(v,rules) for k,v in ctr.items()};ys=effect(p,g);out=[]
 for q in qs:
  a,b=P[q];u,lu=st[a];v,lv=st[b];z=np.where((lu&lv)[:,None],4+np.sign(v-u),np.where(lu,1,np.where(lv,2,0))[:,None]);y=int(np.sign(ys[b]-ys[a]));out.append((3*z+y+1).ravel().astype('u1'))
 return np.asarray(out)
def admission(v):
 return {k:v[k] for k in ('F','V','inc','I','C1','C2','g','X')}
def start(part,srcs):
 o=ROOT/part;o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),start=START[part],seed=SEED,windows=WINS[part],files={p:dig(ROOT/p) for p in srcs}));return o
def done(part,rows):
 wr(ROOT/part/'done.json',dict(utc=time.time(),shards=rows));print(enc([s['rows'] for s in rows]),flush=True)
def store_shard(o,i,ct,rows):
 file=o/('batch_%d.npz'%i);np.savez_compressed(file,**{k:np.asarray([v[k] for v in rows]) for k in rows[0]});res=dict(i=i,rows=len(rows),counts=ct,data=dig(file),raw=dig(o/('raw_%d.jsonl.gz'%i)));wr(o/('exit_%d.json'%i),res);return res

