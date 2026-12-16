"""Independent scalar path through the paid-history target (no new environment run or optimization)."""
from data438 import *
from learn438b import context
def main():
 f=H/'labels_fixed'/'old_0.jsonl.gz'
 with gzip.open(f,'rb') as fp:lbl=next(q for q in map(json.loads,fp) if abs(q['v'][0]-q['v'][1])>1e-8)
 src=S.parent/'field'/'run_0.jsonl.gz';pan=[]
 with gzip.open(src,'rb') as fp:
  for tag,z in map(json.loads,fp):
   if tag=='root':q=z['q'];active=(q['root']==lbl['root'] and q['h']==lbl['source'][3] and q['w']==lbl['source'][2] and q['k']==lbl['source'][1])
   if tag=='held' and active:pan.append(z)
   if tag=='end' and active:break
 assert len(pan)==48
 bank,k=frozen();s,d,v0,feat=context(q,bank,k);cal=rd(S/'strength.json');r=q['r'];tm,fr,to=r[d//2];dl,dh=ED[d];cache={};states={};leaves={}
 def full(i,v):
  raw,edges,c=pan[i];return c[v-1],raw['ref']['steps']+sum(len(raw['ctrl'][str(j)]['tr']) for j in (0,v))
 def purchase(a,b,route):
  if route=='P':z,price=full(b,v0);key=('P',z);w,n=s.update(s.prior,s.nn,v0,z);signal=int(EFFECT[z])
  else:
   raw=pan[a][0];lo,hi=[raw['ctrl'][str(j)] for j in (dl,dh)];obs=lambda v,i:v['tr'][i][0] if i<len(v['tr']) else None;nlo,nhi=len(lo['tr']),len(hi['tr'])
   m=birth(lo['sub'][tm] if nlo>tm else None,fr,lo['tr'][tm][2] if nlo>tm else None,hi['tr'][tm][2] if nhi>tm else None,obs(lo,tm+1),obs(hi,tm+1));s.first(d,m);ix=s.best(s.score(),'ratio');set_reliability(s,cal['alpha'],cal['beta']);base=min(nlo,tm+1)+min(nhi,tm+1);signal=m%5
   if ix<WAIT:dt=LAGS[ix//9];z=reading(obs(hi,tm),obs(lo,tm+dt),obs(hi,tm+dt))[ix%9];price=min(nlo,tm+dt)+min(nhi,tm+dt)
   elif ix<PR:
    ed=EDGEQ[ix-SW];z=pan[b][1][ed]//12;raw2=pan[b][0];price=base+raw2['ref']['steps']+sum(len(raw2['ctrl'][str(j)]['tr']) for j in ED[ed])
   else:z,p=full(b,ix-PR+1);price=base+p
   key=('D',m,z);w,n=s.observe(ix,z)
  if key not in states:states[key]=(s.nominate(w,n)[0],w,n)
  return key,price,signal
 sums=np.zeros(6);jd=np.zeros((5,3));jp=np.zeros((3,3));ncombo=0
 for i in range(4):
  A,Bb,Cc,Ee=[range((i+j)%4*12,((i+j)%4+1)*12) for j in range(4)]
  vals=np.array([[0]+[int(U[y]) for y in pan[h][2]] for h in Ee]);means=vals.mean(0)
  ht=np.array([[np.bincount(1+np.sign(vals[:,a]-vals[:,b]).astype(int),minlength=3)/12 for b in range(4)] for a in range(4)])
  for a in A:
   for b in Bb:
    info=[]
    for rt in ('D','P'):
     key=(a,b,rt)
     if key not in cache:cache[key]=purchase(a,b,rt)
     info.append(cache[key])
    for cc in Cc:
     aa=[];prices=[]
     for state,price,signal in info:
      v,w,ns=states[state];y,p=full(cc,v)
      if (state,y) not in leaves:
       ww,nn=s.update(w,ns,v,y);leaves[state,y]=s.leave(ww,nn,v)
      aa.append(leaves[state,y]);prices.append(price+p)
     u,v=means[aa];g,h=prices;sums+=[max(0,1-g/128)*u,max(0,1-h/128)*v,u,v,g,h];j=ht[aa[0],aa[1]];jd[info[0][2]]+=j;jp[info[1][2]]+=j;ncombo+=1
 err=max(np.max(abs(va/ncombo-np.array(lbl[ky]))) for va,ky in ((sums,'v'),(jd,'jd'),(jp,'jp')))
 assert ncombo==6912 and err<1e-10
 wr(H/'scalar_target_check.json',dict(case=lbl['source'],root=lbl['root'],combinations=ncombo,max_abs_error=float(err),native_source=dig(src),selected='first nonzero contrast in historical old shard 0, not field evidence'));print(err)
if __name__=='__main__':main()

