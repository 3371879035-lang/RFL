from native446b import ARMS
from gates446b import load
from evaluate446 import RootMeans
from basis446 import *
def main():
 d=load('blind',('rt','inc','y','route','first','firstO'));S=RootMeans(d['rt']);n=len(d['rt']);a=np.arange(n)[:,None];b=np.arange(2)[None,:];y=d['y'].mean(2);h=[d['y'][:,:,j::2].mean(2) for j in (0,1)];I=d['inc'][:,None];dead=(64,96,128,160,192,224,256);V=lambda i,m=y:m[a,b,i];y0=V(I);allx=[];raw={}
 for j,nm in enumerate(ARMS):
  one=d['firstO'] if j==5 else d['first'];z=d['route'][...,j,:];c1=one[...,1];c2=c1+z[...,1];v1=one[...,0];v2=z[...,0];y1=V(v1);y2=V(v2);A=(c1*y0+(c2-c1)*y1+(256-c2)*y2)/256
  win1=np.logical_and(*[V(v1,k)>V(I,k) for k in h]);win2=np.logical_and(*[V(v2,k)>V(I,k) for k in h]);tau=np.where(win1,c1,np.where(win2,c2,256));found=win1|win2;curve={t:V(np.where(t<c1,I,np.where(t<c2,v1,v2))) for t in dead}
  raw[nm]=dict(hit=int(found.sum()),initially_hit_then_lost=int((win1&~win2).sum()),final_stably_better_than_brought=int(win2.sum()),censored=int((~found).sum()),restricted_time=S.stat(tau),hit_fraction=S.stat(found),area=S.stat(A))
  allx.append((A,tau,curve,found))
 cmp={}
 for j,k in ((0,4),(0,1),(0,5),(0,2),(0,3),(0,6),(9,8)):
  m,ta,cv,h1=allx[j];v,tb,bv,h2=allx[k];cmp[ARMS[j]+'-'+ARMS[k]]=dict(area_per1000=S.stat((m-v)*1000),restricted_time_diff=S.stat(ta-tb),hit_fraction_diff=S.stat(h1.astype(int)-h2.astype(int)),future_difference_by_deadline={str(t):S.stat((cv[t]-bv[t])*1000) for t in dead},exclusive_hits=[int((h1&~h2).sum()),int((h2&~h1).sum())])
 out=dict(clock_origin='after 7 equal source tickets; contiguous actually billed windows; restriction 256',raw=raw,comparison=cmp);wr(BASE/'clock.json',out);print(enc({s:cmp[s]['restricted_time_diff'] for s in cmp}))
if __name__=='__main__':main()

