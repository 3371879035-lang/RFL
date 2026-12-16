from core417 import *
from raw414 import load,steps
from extract416 import basecheck,check_tour
def verify_trip(R,k,r,z,ps,t,lo,hi,stage):
 d=check_tour(R,k,r,z,ps,t,lo,hi,stage);raw=R[k,z['ids'][0]][0][9]
 for jj,sid in z['ids'][2].items():
  a=R[k,sid][0];tr=a[12] if a[2]=='edit' else a[10];assert z['event'][jj]==observed(raw,tr,z['fire'][jj],z['y'][jj])
 return d
def worker(arg):
 i,o=arg;N=base_net();ct=Counter();pc=Counter();rows=[]
 for dp in sorted((o/'capture'/str(i)).glob('*_practice')):
  w=int(dp.name.split('_')[0]);R,M,ph=load(dp);pc.update(ph)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    bt=basecheck(R,M,k,r,N);ct.update(ordinary=1,failed=r['failed'])
    if bt is None:continue
    ps,cx,x,ik,_=bt;p=menu(r);tar=targets(r);mk,il=M[k,'teach414',r['h']];assert mk[4:]==[p,tar] and ik<il
    for key,start,stage,ids in [('diag',3,'probe',p),('confirm',6,'confirm',tar),('future',9,'judge',tar)]:
     ts=r[key];assert len(ts)==(8 if key=='future' else 3)
     for no,z in enumerate(ts,start):assert set(verify_trip(R,k,r,z,ps,no,il,10**15,stage))==set(ids)
    root,X,c=pack(r,cx,x,ps);obs=np.array([[entry(t,j,'event') for j in p] for t in r['diag']],np.int8);con=np.array([[entry(t,j)[1] for j in tar] for t in r['confirm']],np.int8);fut=np.array([[entry(t,j)[1] for j in tar] for t in r['future']],np.int8)
    # mask length m; first two probes are exactly left and right, others are distinct single clauses
    rows.append((root,np.pad(X,((0,8-len(p)),(0,0))),c,len(p),np.pad(obs,((0,0),(0,8-len(p)),(0,0))),con,fut,int(r['base']>=0),r['rt'],w));ct.update(eligible=1,supported=r['base']>=0,diagnoses=len(p)*3,confirmations=6,judgments=16)
 names='root probes stats num obs confirm future incumbent ids waves'.split();np.savez_compressed(o/f'data_{i}.npz',**{n:np.array(col) for n,col in zip(names,zip(*rows))});return dict(i=i,counts=ct,physical=pc)
if __name__=='__main__':
 o=D/sys.argv[1];head=read(o/'start.json');end=read(o/'exit.json');assert end['complete'] and all(sha(D/k)==v for k,v in head['hash'].items())
 with ProcessPoolExecutor(len(head['ids'])) as ex:rs=list(ex.map(worker,[(i,o) for i in head['ids']]))
 for r,s in zip(rs,end['workers']):assert r['counts']==s['counts'] and r['physical']==s['physical']
 dump(o/'audit.json',dict(complete=True,sources=rs,shards={p.name:sha(p) for p in sorted(o.glob('data_*.npz'))}));print([r['counts'] for r in rs])

