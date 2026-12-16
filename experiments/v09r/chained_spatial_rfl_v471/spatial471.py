from world471 import *
EPOCHS=6
# One spatial vector per paid trajectory; original does not substitute for the repaired side.
SIZE=7+8+9+EPOCHS*11+12
def vector(z,site,q):
 if not z or q[1]<0 or site is None or not z.get('spatial'):return np.zeros(SIZE,'f')
 h=int(np.argmax(site['feat'][8:16]));key=(q[1],q[2],h,q[3]);cache=z.setdefault('_enc',{})
 if key in cache:return cache[key]
 raw=z.get('_raw')
 if raw is None:raw=z['_raw']=np.asarray(z['spatial'],dtype=float)
 f=dirs[h]/np.linalg.norm(dirs[h]);basis=np.array([f,[-f[1],f[0]]]).T
 center=np.asarray(q[1:3]);xy=(raw[:,2:4]-center)@basis/24
 hits=np.flatnonzero(raw[:,6]);last=hits[-1] if len(hits) else -1
 pd=(raw[:,0:2]-center)@basis/24
 out=[1.,float(not z['y'][2]),*xy[-1],float(last>=0),*(pd[last] if last>=0 else [0.,0.])]
 # Empirical departures from the candidate's vicinity, including repeated visits. Roll counts relative to incoming bearing.
 near=np.max(np.abs(raw[:,:2]-center),axis=1)<=2
 use=np.flatnonzero(near & (raw[:,5]>0) & ((np.max(np.abs(raw[:,2:4]-center),axis=1)>2)|np.r_[~near[1:],True]))
 hist=np.bincount((raw[use,4].astype(int)%8-h)%8,minlength=8);out.extend(hist/max(1,len(use)))
 unit=dirs[q[3]%8]/np.linalg.norm(dirs[q[3]%8]);closest=int(np.abs(raw[:,:2]-center).max(1).argmin())
 rot=unit@basis;out.extend([*rot,float(near.any()),min(1,len(use)/4),float(xy[-1]@rot),float((raw[closest,:2]-center)@unit/24),float(closest/256),float(q[3]>=8),float(last/256)])
 for t in (0,closest,len(raw)//2,3*len(raw)//4,max(0,len(raw)-5),len(raw)-1):
  l=raw[t];a=l[7:9]@basis/10;b=l[10:12]@basis/10;d=dirs[int(l[4])%8]@basis
  out.extend([*xy[t],*d,*a,l[9],*b,l[12],(a if l[9] else b)@rot])
 if q[3]>=16:
  radius=(12,23,34)[(q[3]-16)%3];ds=np.max(np.abs(raw[:,:2]-center),axis=1)
  admiss=np.flatnonzero((raw[:,5]>0)&(ds<=radius))
  start=int(admiss[0]) if len(admiss) else -1
  out.extend([1.,radius/34,float((q[3]-16)%2),float(start>=0),(start+1)/256,(ds<=radius).mean(),ds.min()/64,ds.mean()/64,ds[-1]/64,z['n']/256,near.mean(),raw[:,6].mean()])
  v=np.array(out,'f');assert len(v)==SIZE;cache[key]=v;return v
 k=q[3]%8;possible=np.flatnonzero(near & (raw[:,5]>0) & (raw[:,13+k]>=3))
 if len(possible):
  i=int(possible[0]);first=-1
  for j in range(i,len(raw)):
   if raw[j,13+k]==0 or (j>i and raw[j,5] and np.max(np.abs(raw[j,:2]-raw[i,:2]))>=4):break
   action=k+8*int(q[3]>=8 and raw[j,21] and raw[j,22]<=10 and raw[j,13+k]>=4)
   if action!=int(raw[j,4]):first=j;break
  # Relative enemy locations are measured at the previous returned observation, never hidden.
  l=raw[max(0,i-1)];active=raw[i];a=l[7:9]@unit/10;b=l[10:12]@unit/10
  out.extend([1.,float(first>=0),i/256,(first+1)/256,active[13+k]/7,active[21],min(active[22],11)/11,float(active[4]%8==k),a*l[9],l[9],b*l[12],l[12]])
 else:out.extend([0.]*12)
 v=np.array(out,'f');assert len(v)==SIZE;cache[key]=v;return v

