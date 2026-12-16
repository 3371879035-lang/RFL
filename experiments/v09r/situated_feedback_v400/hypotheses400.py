"""Invent executable predicates from real intervention responses. Valuate programs on separate past physical trees."""
from pathlib import Path
import json,gzip,math
from collections import defaultdict,Counter
import numpy as np
from learner400 import prep,inputs,state,CORE,LIVE
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def put(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist())
def util(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
def psi(x,e,t,obs,submitted,executed,o4):
 own=state(obs,executed[-1],executed[4],submitted[-1],np.asarray(o4[:9]));return inputs(x,e,t,own,np.zeros(LIVE,'f'))[1,:CORE+LIVE]
def matches(r,row):return all((row[d]<=cut) if left else (row[d]>cut) for d,cut,left in r['when'])
def fired(r,XX):
 if r['a']<0 or not len(XX):return -1
 sel=np.ones(len(XX),bool)
 for d,cut,left in r['when']:sel &= (XX[:,d]<=cut if left else XX[:,d]>cut)
 ix=np.flatnonzero(sel);return int(ix[0]) if len(ix) else -1
def records(i,n):
 d=P/'run2'/str(i)/f'{n:03}_practice';D={k:j(d/(k+'_evidence.json'))['training']['tree'] for k in ['U','T']};V={k:j(d/(k+'_division.json')) for k in D};raw={k:{} for k in D};refs={}
 for l in gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8'):
  if not l.startswith('["finish",'):continue
  o=json.loads(l);k=o[1]
  if o[4]==D[k]['h'] and o[7][0]=='fixed':raw[k][o[3]]=(o[8],o[9],o[10])
 for l in gzip.open(d/'references.jsonl.gz','rt',encoding='utf8'):
  if not l.startswith('["finished",'):continue
  o=json.loads(l);k=o[2]
  if D[k]['ref']==o[1]:assert o[3]==D[k]['h'] and o[4]==D[k]['root'];refs[k]=o[7]
 rows=[]
 with np.load(d/'public_before.npz') as z:
  for k,t in D.items():
   h=t['h'];rt=t['root'];b=t['b'];g=V[k]['g'][h];x=prep(z[k+'_x'][h],b,g,V[k]['legal'][h]);bs=util(refs[k],raw[k][t['arms'][str(b)]['only']][0],g)
   for es,arm in t['arms'].items():
    e=int(es);orig,tr,sub=raw[k][arm['only']];did=[v[2] for v in tr];base=util(refs[k],orig,g);fv=[];ys=[]
    for tm in range(5,len(tr)):
     fv.append(psi(x,e,tm,tr[tm][0]+[tr[tm][1]],sub[:tm],did[:tm],tr[4][0]));ys.append([util(refs[k],raw[k][rid][0],g)-base for rid in arm['by_time'][str(tm)]])
    rows.append(dict(src=i,k=k,p=n,root=rt,b=b,e=e,g=g,x=x,base=base-bs,feat=np.array(fv,'f').reshape(-1,CORE+LIVE),dy=np.array(ys,int).reshape(-1,4)))
 return rows
def leaves(X,Y):
 # Candidate features and split thresholds come from previously observed states and experimental effects, not from semantic cause labels.
 outs=[];N=len(Y);leaf=max(12,round(math.sqrt(N)*.6))
 def part(ix,cond):
  n=len(ix);v=Y[ix];mean=float(v.mean())
  if n>=2*leaf and len(cond)<4 and np.ptp(v)>0:
   X0=X[ix];cuts=np.quantile(X0,[.15,.35,.5,.65,.85],axis=0);best=0.;split=None
   for cut in cuts:
    mask=X0<=cut;nl=mask.sum(0);nr=n-nl;sy=mask.T@v;score=np.where((nl>=leaf)&(nr>=leaf),(sy-mean*nl)**2*n/np.maximum(nl*nr,1),-1.);d=int(score.argmax())
    if score[d]>best:best=float(score[d]);split=(d,float(cut[d]),mask[:,d])
   if split is not None:
    dim,cut,t=split;part(ix[t],cond+[[dim,cut,True]]);part(ix[~t],cond+[[dim,cut,False]]);return
  outs.append(dict(when=cond,evidence=n,mean=mean))
 part(np.arange(N),[]);return outs
def learn():
 C=j(P/'rehearsal_contract.json');all0=[];vv=[]
 for i in range(8):
  for n in range(C['valuation'][1]+1):(all0 if n<=C['discovery'][1] else vv).extend(records(i,n))
 out=P/'library1';out.mkdir();rules=[];meta={};rsum=[]
 for e in range(4):
  train=[z for z in all0 if z['e']==e and len(z['feat'])];h=[z for z in vv if z['e']==e];X=np.concatenate([z['feat'] for z in train]);Y=np.concatenate([z['dy'] for z in train]).astype(float);m=[]
  m.append(dict(e=e,a=-1,when=[],evidence=len(train),mean=None))
  for a in range(4):
   for s in leaves(X,Y[:,a]):m.append(dict(e=e,a=a,**s))
  for s in m:s['id']=len(rules);rules.append(s)
  H=[]
  for z in h:
   y=[]
   for r in m:
    ix=fired(r,z['feat']);y.append(z['base']+(int(z['dy'][ix,r['a']]) if ix>=0 else 0))
   H.append(y)
  with (out/f'early_{e}.npz').open('xb') as f:np.savez_compressed(f,x=np.stack([z['x'] for z in h]),g=[z['g'] for z in h],Y=np.array(H,'i1'),root=[z['root'] for z in h],src=[z['src'] for z in h],k=[z['k'] for z in h],i=[s['id'] for s in m])
  meta[e]=dict(discovery_root_arms=len(train),valuation_root_arms=len(h),discovery_time_rows=len(Y),rules=len(m),positive_responses=int((Y>0).sum()),harmful_responses=int((Y<0).sum()))
 put(out/'rules.json',rules);put(out/'sources.json',dict(meta=meta,discovery=[[z['src'],z['k'],z['p'],z['root'],z['e']] for z in all0],valuation=[[z['src'],z['k'],z['p'],z['root'],z['e']] for z in vv],new_native=0));print(meta)
class Library:
 def __init__(self):
  loc=P/'library1';self.rule=j(loc/'rules.json');self.db={e:dict(np.load(loc/f'early_{e}.npz')) for e in range(4)}
 def menu(self,x,legal,xforeign):
  sets=[]
  for e in legal:
   D=self.db[e];X=D['x'];dist=np.mean(((X-x)/(X.std(0)+.30))**2,1);ws=np.exp(-2*(dist-dist.min()));ws/=ws.sum();Y=D['Y'];ids=list(map(int,D['i']));mu=ws@Y;order=np.argsort(-mu,kind='stable');sel=[int(order[0])]
   for _ in range(2):
    cand=[int(v) for v in order if v not in sel]
    if not cand:break
    # Explore executable rivals with different previously measured consequences, not three copies of a high-scoring rule.
    def rank(c):return float(mu[c]+.65*min(ws@(Y[:,c]!=Y[:,p]) for p in sel))
    sel.append(max(cand,key=rank))
   gate=float(np.max([0,*mu[sel]])+.35*ws@np.maximum(Y[:,sel].max(1),0));sets.append((gate,e,ws,Y[:,sel],[ids[s] for s in sel],D['root'],D['src']))
  _,e,w,H,ids,rt,src=max(sets,key=lambda t:t[0]);return dict(e=int(e),ids=ids,w=w,H=H.astype(int),root=rt,source=src)
def means(w,H):return np.r_[0.,w@H]
def filt(w,H,q,gain,T):
 like=T[H[:,q]+2,gain+2];p=w*like;return p/p.sum()
def voi(w,H,q,T):
 p=w@T[H[:,q]+2];base=max(means(w,H));out=0.;gain=0.
 for r in range(-2,3):
  ww=filt(w,H,q,r,T);mm=means(ww,H);out+=p[r+2]*max(mm);gain+=p[r+2]*np.sum((mm-means(w,H))**2)
 return float(out-base),float(gain)
def choose(w,H,already,T):
 opts=[a for a in range(H.shape[1]) if a not in already];return max(opts,key=lambda a:tuple(round(v,10) for v in voi(w,H,a,T)))
def best(w,H):v=means(w,H);a=int(v.argmax());return -1 if v[a]<=1e-10 else a-1
if __name__=='__main__':learn()
