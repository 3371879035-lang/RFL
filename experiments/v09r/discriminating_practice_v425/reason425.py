import numpy as np
from archive425 import *
I,J=np.where(~np.eye(4,dtype=bool))
SIG=np.tile(np.asarray(D,int),2)
SCORE=np.tile(np.asarray(DU,float),2)
MAP=SIG[:,None]*5+SIG[None,:]
def aggregate(E,W,y,h):
 # E addresses a (t6,t7) cell with distinct physical draws; 1 unit of weight per historical root.
 bins=E+h[:,None].astype(int)*256
 def hist(v):return np.bincount(bins.ravel(),weights=np.broadcast_to((v/12)[:,None],E.shape).ravel(),minlength=512).reshape(2,16,16)
 return hist(W),hist(W*y)
def estimate(A,Y):
 n=A.sum((1,2));tot=n.sum();raw=A.sum(0);po=(raw+.25/256)/(tot+.25);pi=(n+.5)/(tot+1);joint=pi[:,None,None]*(A+2*po)/(n+2)[:,None,None];m=Y.sum()/max(tot,1e-12);u=(Y.sum((1,2))+2*m)/(n+2);P=joint.sum(0);val=(joint*u[:,None,None]).sum(0);mean=pi@u
 F=val/P-mean;v7=val.sum(0)/P.sum(0)-mean;v6=val.sum(1)/P.sum(1)-mean
 p5=np.bincount(MAP.ravel(),weights=P.ravel(),minlength=25).reshape(5,5);v5=np.bincount(MAP.ravel(),weights=val.ravel(),minlength=25).reshape(5,5)
 return dict(P=P,HQ=joint.sum(2)/pi[:,None],full=F,terminal=(v5/p5-mean)[SIG[:,None],SIG[None,:]],maskfull=v7,maskterm=(v5.sum(0)/p5.sum(0)-mean)[SIG],pre6=v6,pre6term=(v5.sum(1)/p5.sum(1)-mean)[SIG],v=float(mean),pi=float(pi[1]),u=u)
def cross(train,hold):
 A,Y=train;V,T=hold;m=estimate(A,Y);nm=max(V.sum(),1e-12)
 log=float((V.sum(2)*np.log(m['HQ']/m['P'].sum(1)[None,:])).sum()/nm)
 z=m['v']+m['full'];z7=(m['v']+m['maskfull'])[None,:];dy=z-z7
 gain=float((2*T.sum(0)*dy-V.sum(0)*dy*(z+z7)).sum()/nm)
 return log,gain
class Reader:
 def __init__(self):
  m=read(P25/'library'/'library.json');p=P25/'library'/'bank.npz';assert m['sha']==sha(p);self.rules=m['rules'];self.__dict__.update(dict(np.load(p)));self.norm=(self.emb**2).sum(1)
 def prepare(self,e,j,t4,q,t5,m):
  dist=np.maximum(0,self.norm-2*self.emb@e+e@e);near=np.argpartition(dist,159)[:160];dv=dist[near];v=np.exp(-dv/max(1e-5,dv.max()));m4=self.mid[near,j]==t4;m5=self.mid[near,q]==t5
  pair=(m4.sum(1)*m5.sum(1)-(m4&m5).sum(1))/12;prior=(np.average(pair,weights=v)*160+1)/(160+16);w=v*(4*pair+2*prior)/6;w=w*w.sum()/max(w@w,1e-15);ys=self.Y[near,q];folds=self.fold[near]
  out=[]
  for a in (q,1-q):
   cand=[]
   for desc in (0,1):
    b=q*2+desc;x=self.code[near,b];E=16*x[:,a,I].astype(int)+x[:,q,J];h=self.H[near,b];agg=[aggregate(E[folds==s],w[folds==s],ys[folds==s],h[folds==s]) for s in (0,1)]
    l0,g0=cross(agg[0],agg[1]);l1,g1=cross(agg[1],agg[0]);lg=.5*(l0+l1);g=.5*(g0+g1)
    cand.append((g if lg>0 and g>0 else 0.,lg,g,desc,estimate(agg[0][0]+agg[1][0],agg[0][1]+agg[1][1])))
   # Tie with null goes to the null; otherwise best validation gain, not blind utility.
   best=max(cand,key=lambda a:a[0]);score,lg,g,desc,tab=best;out.append(dict(arm=a,desc=desc,r=q*2+desc,ok=bool(score>0),score=score,cv=[[c[1],c[2]] for c in cand],tab=tab if score>0 else None))
  return dict(q=int(q),m=float(m),arms=out,ask=int(out[1]['score']>out[0]['score']))
 def code1(self,c,k,x):
  r=self.rules[c['r']];return int(k)+8*int(x[r['field']]>r['cut'])
def heads(card,which,x,y,kap,read6=True,final=True):
 a=card['arms'][which];m=card['m'];repeated=which==0;n=int(read6 and repeated)+int(final);d=(kap*m+(SCORE[np.asarray(x)] if read6 and repeated else 0)+(SCORE[np.asarray(y)] if final else 0))/(kap+n)
 if a['ok']:
  tab=a['tab']
  if final and read6:f=tab['full'][x,y];s=tab['terminal'][x,y]
  elif final:f=tab['maskfull'][y];s=tab['maskterm'][y]
  elif read6:f=tab['pre6'][x];s=tab['pre6term'][x]
  else:s=f=0
  d,s,f=np.broadcast_arrays(d,m+s,m+f)
 else:d,s,f=np.broadcast_arrays(d,d,d)
 return np.stack((d,s,f),-1)
def glimpse(reader,c,which,k6,x6,k7,x7):
 a=c['arms'][which];return reader.code1(a,k6,x6),reader.code1(a,k7,x7)
def ordinary(m0,prior_count_sum,k5,k6,k7,repeat):
 return float(prior_count_sum+DU[k5]+(DU[k6] if repeat else 0)+DU[k7])
def family(c,chosen,z6,z7,kap,weights,coin,signed_before,oldfull,oldeight):
 # z6,z7 are separate dictionaries by possible chosen question. Each arm reads only its own cell.
 m=c['m'];q=c['q'];w=np.asarray(weights);qidx=c['ask']
 def val(i,mode):
  h=heads(c,i,z6[i],z7[i],kap,read6=mode!='mask',final=mode!='early')
  if mode=='signed':return float(h[0]*w[0]+h[1]*(w[1]+w[2]))
  if mode in ('typed6','signed6') and c['arms'][i]['ok']:
   t=c['arms'][i]['tab'];e=z6[i];v=z7[i];axis=np.arange(16);ix=axis%8==e%8 if mode=='typed6' else SIG==SIG[e]
   h[2]=m+np.average(t['full'][ix,v],weights=t['P'][ix,v])
  if mode=='direct':return float(h[0])
  return float(h@w)
 out={};qs={}
 for nm,i,mode in [('active',qidx,'full'),('repeat',0,'full'),('alternative',1,'full'),('uniform',coin,'full'),('masked',qidx,'mask'),('terminal',qidx,'signed'),('typed6',qidx,'typed6'),('signed6',qidx,'signed6'),('direct_same',qidx,'direct'),('direct_repeat',0,'direct'),('early',qidx,'early')]:
  out[nm]=val(i,mode);qs[nm]=i
 for nm,i in [('ordinary_same',qidx),('ordinary_repeat',0)]:
  out[nm]=float(signed_before+(SCORE[z6[i]] if i==0 else 0)+SCORE[z7[i]]);qs[nm]=i
 out['oldB_one']=float((kap*m+SCORE[z6[0]])/(kap+1));qs['oldB_one']=0
 # Earlier policies are recorded, not represented as probability forecasts or same-cost controls.
 act={nm:int(v>0) for nm,v in out.items()};act.update(old_full=int(oldfull==q),old_eight=int(oldeight==q));return out,act,qs
