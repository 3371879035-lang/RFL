from world487 import *
from concurrent.futures import ProcessPoolExecutor
from collections import Counter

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
 return dict(summary=[*z['y'],z['n']/256],seq=facts.round(5).tolist(),origin=((ref-ctr)@B/32).tolist(),executed=descriptor(v,q),hit=int(z['trigger'][0]>=0),local=int(z['trigger'][1]>=0),k=k)
def hide(a,scalar=False):
 return dict(a,seq=None,origin=[0,0],hit=0,local=0,k=0)

def anchors(z):
 x=z['spatial'];keep=[]
 for flag in (6,5):
  for t in np.flatnonzero(x[:-3,flag])[::-1].tolist():
   a=z['path'][t]
   if all(site_dist(a,b)>3 for b in keep):keep.append(a)
   if len(keep)==3:return keep
 return keep
def atoms(z):
 e=hazard(z);p=z['path'][-1];out=[(*p,k) for k in [28,33,29,30,16,17,18]]
 if e:
  t,x,y=e
  out=[(x,y,k) for k in [16,17,18,28,29,30,33]]+out
  # last safe decision before the first target
  u=np.flatnonzero(z['spatial'][:t,6])
  if len(u):
   j=int(u[-1]);row=z['spatial'][j]
   out=[(*z['path'][j],h) for h in (0,2,4,6) if row[13+h]>=4 and h!=row[4]%8]+out
 for a in anchors(z):
  j=z['path'].index(a);row=z['spatial'][j]
  out.extend([(*a,k) for k in [28,33,29,30]])
  out.extend([(*a,h) for h in (0,2,4,6) if row[13+h]>=4 and h!=row[4]%8])
 return out
def desc1(v,part):
 x,y,k=part
 if k<0:return np.zeros(28)
 c,B,h,_=frame(v);rows=v['spatial'];dist=np.abs(rows[:,:2]-(x,y)).max(1);i=dist.argmin();a=rows[i]
 return np.r_[1,(np.asarray([x,y])-c)@B/32,np.roll(a[13:21],-h)/7,
  [int(k==j) for j in (28,29,30,33,16,17,18,19,40,41)],int(k<8),dirs[k%8]@B if k<8 else [0,0],dist[i]/32,i/len(rows),a[21],min(11,a[22])/11]
def descriptor(v,q):return np.r_[desc1(v,q[4:7]),desc1(v,q[7:10])].astype('f').tolist()
def menu(v,q):
 return [q]+list(screen(v,expand(q,atoms(v))))
def expand(q,raw):
 # compose one intervention at a time. One regional target, at most one forced exit.
 one=q[4:7];out=[]
 if q[-1]>=0:return out
 for b in raw:
  if b==one or b==q[1:4]:continue
  if one[-1]<0:out.append(setedit(q,b));continue
  if 28<=b[-1]<40 and one[-1]>=28:continue
  out.append(setedit(q,one,b))
 return list(dict.fromkeys(out))

def screen(z,qs,overlay=False):
 # group first divergence, KEEP each distinct continuation
 out={};by={}
 for q,(j,a) in zip(qs,divergence(z,qs,overlay)):
  if j<0:continue
  by.setdefault((j,a),[]).append(q)
 for group,values in by.items():
  for q in values:out[q]=group
 return out
def record(v,q,di):
 t,a=di;e=hazard(v)
 if t<0:return [0.]*12
 row=v['spatial'][t];h=int(v['spatial'][t-1,4]%8) if t else 0
 return [1,t/256,(a%8-h)%8/7,int(a>=8),row[4]/16, min(11,row[22])/11,row[21],sum(row[13:21:2]>=4)/4, int(e is not None), (e[0]-t)/256 if e else 0, site_dist(v['path'][t],e[1:])/64 if e else 0, int(q[9]>=0)]
def resource(q):
 if len(q)==10:return [0.]*4
 return [int(q[12]==17),int(q[12]==19),(q[10]-q[7])/64,(q[11]-q[8])/64]
def desc(v,q,z,di):
 return [*desc1(v,q[4:7]),*desc1(z,q[7:10]),*record(z,q,di),*resource(q)]
def candidates(z,q):
 if q[-1]>=0:return {}
 raw=atoms(z)
 if q[6]>=0:
  s=z['spatial'];path=z['path']
  for i in np.flatnonzero(s[:,5]):
   raw.extend((*path[i],int(h)) for h in np.flatnonzero(s[i,13:21]>=3))
  raw.extend((*pt,d) for pt in dict.fromkeys(path) for d in (16,17,18,19))
  targets=[path[-1],*anchors(z)]
  if hazard(z):targets.append(tuple(hazard(z)[1:]))
  raw.extend((*pt,d) for pt in targets for d in (40,41))
 base=screen(z,expand(q,raw),True)
 if 28<=q[6]<40:
  # resource overlay before/after first deviation from observed A
  locs=[path[0],path[-1]]
  if hazard(z):locs.append(tuple(hazard(z)[1:]))
  forks=[a for a in base if 0<=a[9]<8]
  layers=list(dict.fromkeys(setedit(q,q[4:7],(*p,k)) for a in forks for p in [*locs,a[7:9]] for k in (17,19)))
  if layers:
   first=dict(zip(layers,divergence(z,layers,True)))
   for a in forks:
    for p in dict.fromkeys([a[7:9],*locs]):
     for k in (17,19):
      u=a+(*p,k);i,j=base[a];f,b=first[setedit(q,q[4:7],(*p,k))]
      if 0<=f<i:base[u]=(f,b)
      elif k==19 and site_dist(z['path'][i],p)<=10 and s[i,26] and s[i,22]>8:
       v=divergence(z,[u])[0]
       if v[0]>=0:base[u]=v
      else:base[u]=(i,j)
 return base

def batchdesc(v,z,one,new,di):
 # All B anchors occur on z. Match desc1's first nearest-frame rule.
 if one[6]<0:return np.array([desc(v,q,z,di[q]) for q in new],dtype='f')
 idx={p:i for i,p in reversed(list(enumerate(z['path'][:-1])))}
 xy=np.array([q[7:9] for q in new]);typ=np.array([q[9] for q in new])
 s=z['spatial'];n=len(new);c,B,h,_=frame(z)
 ii=np.array([idx[tuple(pt)] if tuple(pt) in idx else np.abs(s[:,:2]-pt).max(1).argmin() for pt in xy])
 a=s[ii];ex=typ<8
 d2=np.c_[np.ones(n),(xy-c)@B/32,np.roll(a[:,13:21],-h,axis=1)/7,typ[:,None]==[28,29,30,33,16,17,18,19,40,41],ex,(dirs[typ%8]@B)*ex[:,None],np.abs(a[:,:2]-xy).max(1)/32,ii/len(s),a[:,21],np.minimum(11,a[:,22])/11]
 ti,act=np.array([di[q] for q in new]).T;head=np.where(ti>0,s[ti-1,4]%8,0);e=hazard(z);a=s[ti]
 rec=np.c_[np.ones(n),ti/256,(act%8-head)%8/7,act>=8,a[:,4]/16,np.minimum(11,a[:,22])/11,a[:,21],(a[:,13:21:2]>=4).sum(1)/4,np.full(n,int(bool(e))), (e[0]-ti)/256 if e else np.zeros(n),np.abs(a[:,:2]-e[1:]).max(1)/64 if e else np.zeros(n),np.ones(n)]
 return np.c_[np.tile(desc1(v,one[4:7]),(n,1)),d2,rec,np.asarray([resource(q) for q in new])].astype('f')
def select_diverse(d,n,rng):
 groups={}
 for q,k in d.items():groups.setdefault(k,[]).append(q)
 a=[rng.choice(g) for g in groups.values()];rng.shuffle(a)
 b=[q for q in d if q not in a];rng.shuffle(b)
 return (a+b)[:n]
def samples(r):
 c=context(r);q=incumbent(c);v=roll(c,0,q,receipt=True);e=hazard(v);pool0=candidates(v,q);rng=random.Random(r)
 opts=[q]+select_diverse(pool0,7,rng);n=len(opts)
 ds=[desc(v,x,v,pool0.get(x,(-1,-1))) for x in opts]
 hist=[encode(v,v,q)];steps=v['n'];first=opts[-1];parent=[0]*n
 for j in range(3):
  a=first if j==0 or len(opts)==1 else rng.choice(opts[1:]);z=roll(c,11+j,a,receipt=True);steps+=z['n'];hist.append(encode(v,z,a))
  if not z['y'][2] and a[-1]<0 and len(opts)<14:
   extra={x:k for x,k in candidates(z,a).items() if x not in opts}
   for u in select_diverse(extra,14-len(opts),rng):
    ds.append(desc(v,u,z,extra[u]));parent.append(opts.index(a));opts.append(u)
 Y=[]
 for t in (101,102,103,104):
  zz=[roll(c,t,o,receipt=True) for o in opts];steps+=sum(z['n'] for z in zz);O=zz[0];k=localtime(O,e);row=[]
  for j,z in enumerate(zz):
   act=any(a!=b for a,b in zip(z['actions'],zz[parent[j]]['actions']))
   repair=int(localtime(z,e)<0 and z['n']>k+8) if k>=0 and act else -1
   inter=0;strict=-1
   if opts[j][-1]>=0:
    B=roll(c,t,single_b(q,opts[j]));steps+=B['n'];A=zz[parent[j]]
    inter=z['y'][2]+O['y'][2]-A['y'][2]-B['y'][2]
    strict=int(not O['y'][2] and not A['y'][2] and not B['y'][2] and z['y'][2] and act and any(f!=g for f,g in zip(z['actions'],B['actions'])) and any(f!=g for f,g in zip(O['actions'],B['actions'])))
   row.append([*z['y'],z['n']/256,int(act),repair,inter,strict])
  Y.append(row)
 return dict(r=r,opts=opts,parent=parent,hist=hist,ds=ds,n=n,targets=Y,steps=steps)
def pool(fn,items,workers=11):
 with ProcessPoolExecutor(max_workers=workers) as ex:return list(ex.map(fn,items,chunksize=1))
if __name__=='__main__':
 data=pool(samples,list(roots('fit')));put('short_samples.json',data);print('sampled',len(data),sum(x['steps'] for x in data))
