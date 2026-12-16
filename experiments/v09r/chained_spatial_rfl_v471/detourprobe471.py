from concurrent.futures import ProcessPoolExecutor
import sys,collections
import world471 as w
import split471 as old
def centers(v):
 s=v.get('spatial',[])
 if not s:return []
 # Observed terminal location and branch last occupied before capture. No future trace used.
 safe=next((row for row in s[::-1] if row[6]),s[max(0,len(s)-12)])
 return list(dict.fromkeys([tuple(s[-1][2:4]),tuple(safe[:2])]))
def qs(v):return [(*pos,k) for pos in centers(v) for k in range(34,43)]
def one(x):
 from detour471 import steer
 w.route=lambda o,head,xy,trail,orig,target,v,reach,base,tags,dist:steer(o,xy,trail,target,v-18,head,reach,orig)
 w.make=old.w.make;w.base=old.w.base;r=x['root'];c=w.context(r);f=x['f'];p=tuple(f['pre']['p']);b=w.base(c);items=[]
 for i,pr in enumerate(f['pairs']):
  if not w.repair(*pr):continue
  opts=qs(pr[1]);counts=collections.Counter();cases=[]
  for j in range(4):
   t=4000+4*i+j;o,d=[w.roll(c,t,pg,receipt=True) for pg in (b,p)];case=dict(rep=w.repair(o,d),branch=any(k[5] for k in o['spatial'][:max(0,o['when'][0])]),win=[])
   if case['rep']:
    site=o['ev'][0]
    for q in opts:
     if not any(sum(v>0 for v in k[13:21:2])>=2 and w.site_dist(k[:2],q[:2])<=(11,20,32)[(q[2]-16)%3] for k in o['spatial'][:o['when'][0]]):continue
     z=w.roll(c,t,(p[0],*q))
     if not z['y'][2]:continue
     u=w.roll(c,t,(b[0],*q));k=w.kind([dict(w.trim(v),bypass=site not in v['path']) for v in (o,d,u,z)])
     if k:case['win'].append([q,k]);counts[q]+=1
   cases.append(case)
  items.append(dict(r=r,i=i,fixed=max(counts.values(),default=0),t=cases))
 return items
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=3) as ex:x=sum(ex.map(one,old.w.read('dev1.json')),[])
 ts=[k for v in x for k in v['t']];st=dict(rep=sum(k['rep'] for k in ts),reachable=sum(k['branch'] and k['rep'] for k in ts),any=sum(bool(k['win']) for k in ts),fixed=sum(k['fixed'] for k in x))
 w.put('detourprobe.json',dict(stat=st,rows=x));print(st)

