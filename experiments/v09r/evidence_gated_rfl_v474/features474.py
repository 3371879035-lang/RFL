from world474 import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
TRIAL=(2,*EMPTY)
def digest(x):return N.ar.dig(x)
def frame(v):
 s=v['spatial'];k=next((i for i,z in enumerate(s) if z[5]),0)
 h=s[max(k-1,0)][4]%8 if k else 0;f=dirs[h].astype(float);f/=np.linalg.norm(f)
 return np.array(s[k][:2]),np.array([f,[-f[1],f[0]]]).T,h,k
def encode(v):
 # In the trajectory's own decision frame. Eight equal progress bins, no identifier or padding lengths.
 center,B,h,k=frame(v);s=v['spatial'];x=np.array([row[:26] for row in s],float);points=(x[:,2:4]-center)@B/32
 d1=x[:,7:9]@B/10;d2=x[:,10:12]@B/10;F=dirs[x[:,4].astype(int)%8]@B
 buf=np.array([min(row[26],key=lambda v:max(map(abs,v))) if row[26] else [0,0] for row in s],float)@B/10
 raw=np.column_stack([points,F,x[:,5:7],d1,x[:,9],d2,x[:,12],np.roll(x[:,13:21],-h,axis=1)/7,x[:,21],np.minimum(11,x[:,22])/11,x[:,23],x[:,24]/50,x[:,25]/32,buf,[bool(r[26]) for r in s]])
 bins=np.linspace(0,len(s),9).astype(int);seq=[]
 for a,b in zip(bins,bins[1:]):
  seg=raw[min(a,len(s)-1):max(a+1,b)];seq.append(np.r_[seg.mean(0),seg[-1,:2],np.min(seg[:,21]),np.max(seg[:,22])])
 return dict(seq=np.asarray(seq,'f').tolist(),summary=[*v['y'],v['n']/256])
def common(c,v):
 st=v['sites'];site=st[0]['xy'] if st else v['path'][0];end=v['path'][-1]
 q=[base(c),TRIAL,(2,*end,28),(2,*site,30),(2,*site,23)]
 elig=[s for s in st if len(s['ex'])>=2]
 if elig:
  s=elig[len(elig)//2];q.extend([(2,*s['xy'],s['ex'][0]),(2,*s['xy'],s['ex'][-1]+8)])
 return q
def extras(v,receipt):
 if not receipt:return []
 # Translate the received endpoint / last high-junction segment into an address on the current public trace.
 ctr,B,_,_=frame(v);seq=receipt['seq'];spots=[v['path'][0],*[s['xy'] for s in v['sites']],v['path'][-1]]
 out=[]
 for row,code in [(seq[-1],33),(max(seq,key=lambda s:s[5]),29)]:
  goal=ctr+32*np.array(row[-4:-2])@B.T
  spot=min(spots,key=lambda p:site_dist(p,goal));out.append((2,*spot,code))
 return out
def descriptor(v,q):
 ctr,B,h,k=frame(v);xy=q[1:3];active=q[1]>=0
 if active:
  row=min(v['spatial'],key=lambda r:site_dist(r[:2],xy));rel=(np.array(xy)-ctr)@B/32;clear=np.roll(row[13:21],-h)/7
 else:rel=np.zeros(2);clear=np.zeros(8)
 direct=q[3] if 0<=q[3]<16 else -1
 return [*np.eye(4)[q[0]],*rel,*clear,*[int(q[3]==a) for a in (23,28,29,30,33)],int(direct>=8),*(dirs[direct%8]@B if direct>=0 else [0,0])]
def views(e,a,q):
 return [e['seq'],(a['seq'] if a and 'seq' in a else np.zeros_like(e['seq'])),[*e['summary'],*(a['summary'] if a else [0]*4),float(a is not None),float(a is not None and 'seq' in a),*q]]
def samples(r):
 c=context(r);v=roll(c,0,base(c),receipt=True);a=roll(c,11,TRIAL,receipt=True);e=encode(v);ans=encode(a);cs=common(c,v)
 opts=cs+extras(v,ans);steps=v['n']+a['n'];Y=[]
 for t in (101,102,103):
  z=[roll(c,t,q) for q in opts];steps+=sum(u['n'] for u in z)
  Y.append([[*u['y'],u['n']/256,int(u['routehit']>=0 or q[1]<0)] for q,u in zip(opts,z)])
 return dict(r=r,entry=e,receipt=ans,ds=[descriptor(v,q) for q in opts],n=len(cs),targets=Y,steps=steps)
def pool(fn,items,workers=8):
 with ProcessPoolExecutor(max_workers=workers) as ex:return list(ex.map(fn,items,chunksize=1))
if __name__=='__main__':
 data=pool(samples,list(roots('fit')));put('short_samples.json',data);print('sampled',len(data),sum(x['steps'] for x in data))

