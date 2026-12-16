from task436 import *
from actor436 import Model
def main():
 while not (HOME/'fit'/'done.json').exists():time.sleep(2)
 from learn436 import loadall
 o=HOME/'fit';fit=rd(o/'done.json');mp=[o/q['file'] for q in fit['selected']];assert [dig(p) for p in mp]==[q['sha'] for q in fit['selected']];M=Model(mp)
 data,fold,ct=loadall();cal=np.flatnonzero(fold<=1);rng=np.random.default_rng(436991);grid=[.25,.5,1,2,4,8,16,32,64,256,np.inf];loss=np.zeros(len(grid));count=0
 for ix in cal:
  w,s=M.start(data['x'][ix]);d=s['d'];T=rng.permutation(24);S=data['s'][ix,T[:5],d];ticket,L,_=M.ask(w,d,S,int(ix));pair=ticket['chosen']['pair'];p=M.read(w,d,pair,dict(zip(range(5),data['z'][ix,T[:5],d])),L,S,'active')
  # All three legal nonzero complete programs represented. No unseen field outcomes or future-driven nomination.
  for v in (1,2,3):
   for t,yys in [(T[5],T[6:15]),(T[15],T[16:])]:
    y=data['c'][ix,t,v-1];held=data['c'][ix,yys,v-1];wt=normal0(p*M.C[:,v-1,y]);base=wt@M.C[:,v-1];one=np.eye(9)[y]
    for j,k in enumerate(grid):
     pred=base if np.isinf(k) else (k*base+one)/(k+1);loss[j]+=-np.log(np.maximum(pred[held],1e-30)).sum()
    count+=len(held)
 j=int(loss.argmin());wr(o/'calibration.json',dict(complete=True,roots=len(cal),grid=[None if np.isinf(k) else k for k in grid],loss=(loss/count).tolist(),selected=None if j==len(grid)-1 else grid[j],checks=count,weights=[dig(p) for p in mp],code=dig(Path(__file__)),source='separate numeric roots, destination measurements disjoint from probes and confirmation'))
def normal0(x):return x/x.sum()
if __name__=='__main__':main()

