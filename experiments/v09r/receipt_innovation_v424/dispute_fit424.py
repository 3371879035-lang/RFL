from card424 import *
from train424 import load_data
from actor424 import propensity,after,project,routes as rts
def fit():
 d=load_data();_,_,ws,*_=loadall();I=np.flatnonzero((d['w']%5==4)&(d['fund']>0)&(d['inc']==0));arr=[];idx=set();anchors=0;mass=0
 for i in I:
  x,ma,h,sg,m=(d[k][i] for k in ('x','mass0','hist','sg','m'));p=propensity(x,ma,ws['p']);q=int(d['q'][i]);base=int(d['base'][i]);v=after(x,p,h,sg,m,ws['full'],'full');s=project(v,p,'typed');a=rts(v,base)[q].ravel();b=rts(s,base)[q].ravel();n=np.rint(d['F'][i,q].ravel()*6).astype(int);assert n.sum()==6;done=False
  for j in np.flatnonzero(n*(a!=b)):
   if {a[j],b[j]}!={-1,q}:continue
   v0=s[q].reshape(16,2)[j,q];v1=v[q].reshape(16,2)[j,q];y=d['Y'][i,q];k=n.copy();k[j]-=1
   for f in np.flatnonzero(k):arr.append((v0,v1,y,DU[f%8],n[j]*k[f]/30))
   done=True;mass+=n[j]
  if done:idx.add(int(d['id'][i]));anchors+=1
 u,v,y,z,w=np.asarray(arr).T
 def ls(x,r):
  den=np.sum(w*x*x);num=np.sum(w*x*r);return dict(value=float(np.clip(num/den,0,1)),unconstrained=float(num/den),num=float(num),den=float(den))
 a=ls(v-u,y-u);m=u+a['value']*(v-u);g=ls(z-m,y-m);end=m+g['value']*(z-m);out=P24/'dispute_fit';out.mkdir();dump(out/'model.json',dict(complete=True,lambda_history=a,gamma_actual=g,anchors_with_disputes=anchors,unique_root_ids=len(idx),historical_first_reads_with_disputes=mass,ordered_pairs=int(mass*5),eligible_anchors=len(I),old_selection_sample=True,fit=sha(P24/'fit2'/'exit.json'),data=sha(P24/'data1'/'done.json'),plan=sha(P24/'DISPUTE.md'),code=sha(P24/'dispute_fit424.py'),weighted_mse={k:float(np.average((h-y)**2,weights=w)) for k,h in [('eight',u),('full',v),('mixture',m),('plus_practice',end)]}));print(a,g,anchors,len(idx),mass)
if __name__=='__main__':fit()
