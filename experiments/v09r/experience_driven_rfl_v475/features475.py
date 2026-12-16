from world475 import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
TRIAL=(2,*EMPTY)
def digest(x):return N.ar.dig(x)
def frame(v):
 s=v['spatial'];k=next((i for i,z in enumerate(s) if z[5]),0)
 h=s[max(k-1,0)][4]%8 if k else 0;f=dirs[h].astype(float);f/=np.linalg.norm(f)
 return np.array(s[k][:2]),np.array([f,[-f[1],f[0]]]).T,h,k

def encode(v,z,q):
 # Five point windows in the entry junction frame. Only innovations after the last identical prefix enter F.
 ctr,B,h,_=frame(v);x=z['spatial'];u=v['spatial'];k=0
 if z is not v:
  n=min(len(x),len(u));m=np.flatnonzero(np.any(x[:n,:13]!=u[:n,:13],1))
  k=int(m[0]) if len(m) else n
 # Static origin for novel displacement: last known shared position, not donor coordinates.
 ref=x[min(k,len(x)-1),:2] if z is not v else ctr
 new=x[k:];facts=np.zeros((5,18))
 if len(new):
  p=(new[:,2:4]-ref)@B/32;close=np.minimum(11,new[:,22])/11
  raw=np.column_stack((p,dirs[new[:,4]%8]@B,new[:,5:7],new[:,7:9]@B/10,new[:,9],new[:,10:12]@B/10,new[:,12],close,new[:,21],new[:,23],new[:,24]/50,new[:,26]/2,(new[:,13:21]>=4).sum(1)/8))
  bins=np.linspace(0,len(raw),5).astype(int)
  for j in range(4):facts[j]=raw[bins[j]:max(bins[j]+1,bins[j+1])].mean(0)
  facts[4]=raw[-1]
 # prefix features available to all real-space branches; no road rays from the donor
 return dict(summary=[*z['y'],z['n']/256],seq=facts.round(5).tolist(),origin=((ref-ctr)@B/32).tolist(),executed=descriptor(v,q),hit=int(z['routehit']>=0),local=int(z['localhit']>=0),k=k)
def hide(a,scalar=False):
 return dict(a,seq=None,origin=[0,0],hit=0,local=0,k=0)
def common(c,v):
 st=v['sites'];site=st[0]['xy'] if st else v['path'][0];end=v['path'][-1]
 q=[base(c),TRIAL,(2,*end,28),(2,*site,30),(2,*site,31)]
 elig=[s for s in st if len(s['ex'])>=2]
 if elig:
  s=elig[len(elig)//2];q.extend([(2,*s['xy'],s['ex'][0]),(2,*s['xy'],s['ex'][-1]+8)])
 return q
def extras(v,receipt):
 if not receipt or receipt['seq'] is None:return []
 # Translate the received endpoint / last high-junction segment into an address on the current public trace.
 ctr,B,_,_=frame(v);seq=receipt['seq'];spots=[v['path'][0],*[s['xy'] for s in v['sites']],v['path'][-1]]
 out=[]
 for row,code in [(seq[-1],33),(max(seq,key=lambda s:s[5]),29)]:
  goal=ctr+32*(np.array(row[:2])+receipt['origin'])@B.T
  spot=min(spots,key=lambda p:site_dist(p,goal));out.append((2,*spot,code))
 return out
def descriptor(v,q):
 ctr,B,h,k=frame(v);xy=q[1:3];active=q[1]>=0
 if active:
  row=v['spatial'][np.abs(v['spatial'][:,:2]-xy).max(1).argmin()];rel=(np.array(xy)-ctr)@B/32;clear=np.roll(row[13:21],-h)/7
 else:rel=np.zeros(2);clear=np.zeros(8)
 direct=q[3] if 0<=q[3]<16 else -1
 return [*np.eye(4)[q[0]],*rel,*clear,*[int(q[3]==a) for a in (31,28,29,30,33)],int(direct>=8),*(dirs[direct%8]@B if direct>=0 else [0,0])]

def samples(r):
 c=context(r);v=roll(c,0,base(c),receipt=True);cs=common(c,v);opts=cs.copy()
 hist=[encode(v,v,cs[0])];steps=v['n']
 for t in range(3):
  q=cs[1] if t==0 else cs[2+seed(r,t,'explore')%(len(cs)-2)]
  z=roll(c,11+t,q,receipt=True);steps+=z['n'];a=encode(v,z,q);hist.append(a)
  for u in extras(v,a):
   if u not in opts:opts.append(u)
 Y=[]
 for t in range(101,107):
  z=[roll(c,t,q) for q in opts];steps+=sum(u['n'] for u in z)
  Y.append([[*u['y'],u['n']/256,int(u['routehit']>=0 or q[1]<0)] for u,q in zip(z,opts)])
 return dict(r=r,hist=hist,ds=[descriptor(v,q) for q in opts],n=len(cs),targets=Y,steps=steps)
def pool(fn,items,workers=14):
 with ProcessPoolExecutor(max_workers=workers) as ex:return list(ex.map(fn,items,chunksize=1))
if __name__=='__main__':
 data=pool(samples,list(roots('fit')));put('short_samples.json',data);print('sampled',len(data),sum(x['steps'] for x in data))
