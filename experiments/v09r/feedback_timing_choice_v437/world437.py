from pathlib import Path
import os,sys,json,gzip,time,hashlib
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
HOME=Path(__file__).resolve().parent;P=HOME.parent/'signed_condition_trials_v436';sys.path.insert(0,str(P))
import task436 as old
from task436 import e,np,ED,D,V,rd,wr,dig,enc,Counter
SEED=43710319;START={'practice':1143143700000,'blind':1165143700000};WINDOW={'practice':8,'blind':6};LAGS=(2,4,7);SC=9;WAIT=27;SW=27;PR=29;Q=32;M=20;EFFECT=np.where(V<0,0,np.where(V>0,2,1));EDGEQ=(1,3)
def setup(i,phase,out):
 c=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'].update(START)
 S,lib,ip,early,late=e.old.ev.sameC((c,out/'world'),i,None)
 return S,c,lib,ip,early,late,{k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:e.old.ev.oldmodel(i,k) for k in 'UT'}
def cases(i,phase,o,counts):
 S,c,lib,ip,el,lt,ag,prev=setup(i,phase,o)
 for w in range(WINDOW[phase]):
  panel=S.panel(phase,w,84)[0]
  for k in 'UT':
   z=panel[k];ref=e.old.ev.V.public_rule(z,lib[k],ip[k])[0];B=e.Quiet(S,c,k,z,ref,phase,w,el[k],lt[k],e.Null());rng=np.random.default_rng(SEED+i*96293+w*491+int(k=='T')*1223+int(phase=='blind')*2473)
   for ix in rng.permutation(np.flatnonzero(z['reach']))[:24]:
    h=int(ix);rr,p=e.old.ordinary(B,ag[k],z,h,prev[k],rng);counts['arrivals']+=1;counts['failed']+=rr['failed']
    if p is None:continue
    bo,ep=p;a,*other=[tuple(map(int,v)) for v in rr['opts']];b=next((v for v in other if v[0]!=a[0]),None)
    if b is None:continue
    rules=sorted([a,b]);j=e.Case(B,rr,ep,rules);ties=[];ys=[]
    for t in (0,1):
     rf,cr=j.obs(t,(0,3));ties.append([cr[0]['bit'],cr[3]['bit'],rf['bit']]);ys.append(int(V[j.confirm(t,3)]))
    tied=ys==[0,0];counts['two_legal']+=1;counts['double_tie']+=tied
    if tied or phase!='blind':
     counts['enrolled']+=1;yield dict(i=i,k=k,w=w,h=h,root=rr['rt'],g=rr['g'],r=rules,ties=ties,x=e.packx(bo,rules,rr['g'],ties).tolist(),original=e.reduced(bo)),j
    B.cache.clear();B.re.clear();B.ro.clear()
   counts.update({'native_'+a:n for a,n in B.ct.items()})
def birth(asked,src,dl,dh,nlo,nhi):
 a=0 if asked is None else 1 if asked!=src else 2 if dl==dh else 3
 g=0 if nlo is None and nhi is None else 1 if nhi is None else 2 if nlo is None else 3 if nlo[1:9]==nhi[1:9] else 4
 return 5*a+g
def reading(x,yl,yh):
 if yl is None or yh is None:return [0 if yl is None and yh is None else 1 if yh is None else 2]*SC
 return [4+int(v>u)-int(v<u) for v,u in zip(yh[1:9],x[1:9])]+[4+int(yl[1:9]!=yh[1:9])]
def panel_one(raw,rules,z,c):
 cr=raw['ctrl'];cr={int(k):v for k,v in cr.items()};length=[len(cr[i]['sub']) for i in range(4)];rf=raw['ref']['steps'];mm=[];ww=[];pp=[]
 for d,(l,h) in enumerate(ED):
  t,fr,to=rules[d//2];a,b=cr[l],cr[h];na,nb=length[l],length[h];x=b['tr'][t][0] if nb>t else None
  def obs(k,j):return cr[k]['tr'][j][0] if length[k]>j else None
  m=birth(a['sub'][t] if na>t else None,fr,a['tr'][t][2] if na>t else None,b['tr'][t][2] if nb>t else None,obs(l,t+1),obs(h,t+1));mm.append(m)
  ww.append([j for dt in LAGS for j in reading(x,obs(l,t+dt),obs(h,t+dt))]);pp.append([sum(min(length[k],t+dt)-min(length[k],t+1) for k in (l,h)) for dt in LAGS])
 sc=[length[ED[d][0]]+length[ED[d][1]]+rf for d in EDGEQ]+[length[0]+length[v]+rf for v in (1,2,3)]
 return mm,ww,pp,[int(z[d])//12 for d in EDGEQ]+list(c),sc

