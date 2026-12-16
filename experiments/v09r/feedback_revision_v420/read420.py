from source420 import *
from read419 import opening,verify_trip,fresh
def worker(arg):
 i,out,wire=arg;M=oldactor(False);ch=learned(False);N=base_net();ct=Counter();phy=Counter();samples=[]
 for folder in sorted((out/'capture'/str(i)).glob('window_*')):
  _,w,k=folder.name.split('_');w=int(w);rr,ms,z,gr,cs,c,p,bill=opening(folder,i,k,w,wire,'practice',N,M);ct.update(c);phy.update(p);idx,study=next((ii,a[1]) for ii,a in ms if a[0]=='study20');seal,mark=next((ii,a[1]) for ii,a in ms if a[0]=='seal20');fund=set(gr['0']+gr['1']);ex={u:askone(M,ch,c)[0] for u,c in cs.items() if u in fund or c['inc']};assert idx<seal and mark==study==z['study']==ex and gr==z['funded']
  for u,j in study.items():
   r=z['rows'][u];c=cs[u];wi=int(u.split(':')[0]);R=rr[wi];tar=c['tar'];O=[];cost=[];assert len(r['O20'])==12 and len(r['Y20'])==24
   for t,tr in enumerate(r['O20'],4):
    st=verify_trip(R,k,r,tr,c['ps'],t,idx,seal,'paid20');assert set(st)=={tar[j]};O.append(token(tr,tar[j]));cost.append(st[tar[j]])
   Y=[fresh(R,k,r,sids,c['ps'],t,seal,'future20') for t,sids in enumerate(r['Y20'],24)];samples.append((c['root'],c['px'],c['stats'],c['inc'],c['s'],c['o'],j,O,cost,Y,u in fund,r['rt'],w,k=='T'))
  ct.update(study=len(study),paid_wholes=12*len(study),future_wholes=48*len(study))
 names='root px stats inc first receipt ask O cost Y fund id window track'.split();d={k:np.array(a,dtype=np.float32 if k in ('root','px') else np.int64 if k=='id' else np.int16) for k,a in zip(names,zip(*samples))};file=out/f'data_{i}.npz';np.savez_compressed(file,**d);return dict(i=i,counts=ct,physical=phy,sha=sha(file))
if __name__=='__main__':
 out=P20/sys.argv[1];s=read(out/'start.json');e=read(out/'exit.json');assert e['complete'] and all(v==sha(P20/k) for k,v in s['versions'].items()) and s['v419']==sha(V19/'fit1'/'exit.json')
 with ProcessPoolExecutor(len(s['ids'])) as ex:r=list(ex.map(worker,[(i,out,s['wire']) for i in s['ids']]))
 for a,b in zip(r,e['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(out/'audit.json',dict(complete=True,workers=r));print([(a['i'],a['counts']) for a in r])

