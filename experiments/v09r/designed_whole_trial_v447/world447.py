from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent;OLD446=HERE.parent/'surprise_to_inquiry_v446';sys.path.insert(0,str(OLD446))
from questions446 import *
from factual446 import greedy
from world441 import TapeSource,SimpleNamespace,replace
ROOT=Path(__file__).resolve().parent; SEED447=44731209;START447={'practice':4100447000000,'trial':4230447000000,'blind':4360447000000};WINDOW447={'practice':14,'trial':7,'blind':8}
# Physical actuator is part of the simulator, never a learner input. No lookup of outcomes for selecting a tape.
OFFSET=2000000
def stamp(base,d,r):
 if d==0:return base
 idx=(d-1)//2;on=(d-1)%2;return OFFSET+int(base)*128+2*int(r[idx][0])+on
class Lab447(Board):
 def __init__(self,*a):super().__init__(*a);self.ctrl447={}
 def world(self,a,t):
  if t<OFFSET:return super().world(a,t)
  key=(a['h'],t)
  if key in self.ctrl447:return self.ctrl447[key]
  bt,slot=divmod(t-OFFSET,128);begin,on=divmod(slot,2);parent=super().world(a,bt);ss=parent.st.s.spec;ds=tuple((bool(on),*v[1:]) if begin<=j<begin+3 else v for j,v in enumerate(ss.disturbances));assert begin>=a['cut']
  vv=SimpleNamespace(st=SimpleNamespace(s=TapeSource(self.W.st.s,a['rt'],replace(ss,disturbances=ds))));self.ctrl447[key]=vv;return vv
def cases447(i,ph,out,ct,limit=None):
 cfg=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];cfg['seed']=SEED447;cfg['starts'].update(START447);S,lib,ip,early,late=e.old.ev.sameC((cfg,out/'world'),i,None);ag={k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:e.old.ev.oldmodel(i,k) for k in 'UT'};n=0
 for w in range(WINDOW447[ph]):
  panel=S.panel(ph,w,84)[0]
  for k in 'UT':
   z=panel[k];ref=e.old.ev.V.public_rule(z,lib[k],ip[k])[0];args=(S,cfg,k,z,ref,ph,w,early[k],late[k],e.Null());orig=e.Quiet(*args);tw=[Lab447(p,*args) for p in P0];rng=np.random.default_rng(SEED447+i*96293+w*491+int(k=='T')*1223+('practice','trial','blind').index(ph)*2473)
   for h in rng.permutation(np.flatnonzero(z['reach']))[:20]:
    h=int(h);r,pack=e.old.ordinary(orig,ag[k],z,h,prev[k],rng);ct['arrivals']+=1;ct['failed']+=int(r['failed'])
    if pack is None:continue
    bo,ep=pack;a,*others=[tuple(map(int,v)) for v in r['opts']];b=next((v for v in others if v[0]!=a[0]),None)
    if b is None:continue
    rules=sorted((a,b));j=e.Case(orig,r,ep,rules);ties=[];cy=[]
    for t in (0,1):
     ff,rr=j.obs(t,(0,3));ties.append([rr[0]['bit'],rr[3]['bit'],ff['bit']]);cy.append(j.confirm(t,3))
    ct['two_legal']+=1
    if np.all(e.nn(np.asarray(cy))==0):
     ct['enrolled']+=1;src=dict(i=i,k=k,w=w,h=h,root=int(r['rt']),g=r['g'],r=rules,ties=ties,original=e.reduced(bo),x=e.packx(bo,rules,r['g'],ties).tolist());yield src,[e.Case(z0,r,ep,rules) for z0 in tw];n+=1
     if limit and n>=limit:return
    for z0 in (orig,*tw):clear(z0)
    for z0 in tw:z0.ctrl447.clear()
def pairproof(board,t,I,V):
 rf,ctrl=board.obs(t,tuple(sorted({I,V})));return dict(t=int(t),ref=rf,ctrl={v:ctrl[v] for v in sorted({I,V})})
def feature(p,I,V,r,g):
 c={int(k):v for k,v in p['ctrl'].items()};A=c[I];B=c[V];a=A['tr'];b=B['tr'];T=len(a);U=len(b);l=min(T,U);dd=next((j for j in range(l) if a[j][2]!=b[j][2]),l)
 sym=[(T-U)/16.,float(A['sub']!=B['sub']),float([v[2] for v in a]!=[v[2] for v in b]),(l-dd)/16.]
 for t,_,_ in r:
  for off in (0,1,2):
   j=t+off;oa=a[j][0][1:9] if j<T else [0]*8;ob=b[j][0][1:9] if j<U else [0]*8;sym+=list((np.asarray(ob)-oa)/8.);sym+=[float(j<U)-float(j<T),(b[j][2] if j<U else -1)/3.-(a[j][2] if j<T else -1)/3.]
 y=effect(B['bit'],p['ref']['bit'],g)-effect(A['bit'],p['ref']['bit'],g);price=p['ref']['steps']+sum(len(q['sub']) for q in c.values())
 return np.asarray(sym,'f4'),int(y),int(price)
def context(src,inc,V,f0,c1,c2,pr,E,last):
 return np.r_[src['x'],np.eye(4)[inc],np.eye(4)[V],int(V==f0),c1/128.,c2/128.,pr,np.asarray(E)[V],np.asarray(E)[inc],last].astype('f4')
def inherited(src,boards,stuff,note,ct):
 L,atlas,pol,gen,buyer,theta,cfg=stuff;base,cc,ids,side,h,I,srcbill=initial(src,boards,L,atlas,cfg,note,ct);out=[]
 for b in (0,1):
  note('branch',b);j=boards[side^b];d=Desk(j,src,L,base,note,ct);f,fO,hf,ho,E,co,oq,no,cz,cp=open_pair(d,src,atlas,cc,ids,h,I,pol);r=src['r'];old=oldq(co,r,atlas,ids,no,cz,pol);qp=gen.make(0,E,co,r,atlas,ids,no,cz,pol,(old,-1,np.zeros(5)));qe=gen.make(1,E,co,r,atlas,ids,no,cz,pol,qp);xx=np.stack([compact(z[0],z[2]) for z in (qp,qe)]);act=greedy(theta,buyer,xx,E,same(qp[0],qe[0]),co.valid)[0];note('prior_route',act)
  if act:res,_,_=probe(d,'self',22,hf,f[0],cp,oq,(qp,qe)[act-1][0])
  else:res,_=d.ordinary('self',22,hf,f[0],cp,oq)
  qo,_,_=Splan(ho,fO[0],cp);ro,_=d.ordinary('ordinary',22,ho,fO[0],cp,qo);pO=Composer(ho,fO[0],cp,cc).adv;lan=[]
  for k,(v0,rr,pr,Er) in enumerate(((f,res,co.adv,E),(fO,ro,pO,np.zeros_like(E)))):
   inc=int(v0[0]);V=int(rr[2]);F=int(rr[0]);raw=pairproof(j,24,inc,V);xx,dy,_=feature(raw,inc,V,r,src['g']);xx=context(src,inc,V,F,v0[1],rr[1],pr,Er,xx);eligible=inc!=V and dy==0;v=dict(inc=inc,V=V,F=F,I=int(I),C1=int(v0[1]),C2=int(rr[1]),X=xx,g=bool(eligible),dy=dy);note('ready',[b,k,v]);lan.append(v)
  out.append((j,lan))
 return out,srcbill
def tools447():
 L=Library();return L,BothAtlas(L),Policy(),Bank(),rd(OLD446/'buyer'/'lock.json')['models']['full'],np.asarray(rd(OLD446/'factual'/'lock.json')['aligned']),rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json')
