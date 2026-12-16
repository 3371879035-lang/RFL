from shared415 import *
from raw414 import load,verify
def worker(args):
 i,out=args;stat=Counter();phys=Counter();fields={n:[] for n in ('ctx','X','Q','N','S','Y','ids','panel')}
 for dp in sorted((out/'capture'/str(i)).glob('*_practice')):
  w=int(dp.name.split('_')[0]);R,M,pc=load(dp);phys.update(pc)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    h=r['h'];b,ix=R[k,r['first'][0]];rf,ir=R[k,r['first'][1]];assert M[k,'issue_B',h][1]<ix<ir and b[4:6]==rf[4:6]==[h,-1] and bool(b[8]&r['g'])!=r['failed'];stat.update(ordinary=1,failed=r['failed'])
    if 'q' not in r:assert (k,'teach414',h) not in M;continue
    marker,il=M[k,'teach414',h];ps=programs(r['opts']);n=len(ps);q=r['q'];menu=r['menu'];assert menu==list(range(n)) and ir<il and marker[4:]==[q,menu];one=r['first_test']
    assert set(verify(R,k,r,one,ps,0,il,10**15,'first'))=={q};S=np.zeros((4,21),np.uint8);Y=np.zeros((21,16),np.uint8)
    for t,tt in enumerate(r['teaching'],1):
     assert set(verify(R,k,r,tt,ps,t,il,10**15,'teaching'))==set(menu);sym=[symbol(tt['y'][str(j)]) for j in menu]
     if t<=4:S[t-1,:n]=sym
     else:Y[menu,sym]+=1
    assert len(r['teaching'])==8 and np.all(Y[:n].sum(1)==4);cx,x=encode(b[9],r['g'],r['opts'],ps)
    for nm,val in zip(fields,(cx,np.pad(x,((0,21-n),(0,0))),[q,symbol(one['y'][str(q)])],n,S,Y,r['rt'],w)):fields[nm].append(val)
    stat.update(eligible=1,whole_trial_visits=(n-6)*8,all_menu_visits=n*8)
 np.savez_compressed(out/f'source_{i}.npz',**{k:np.asarray(v) for k,v in fields.items()});return dict(i=i,counts=stat,physical=phys)
if __name__=='__main__':
 out=ROOT/sys.argv[1];h=read(out/'start.json');end=read(out/'exit.json');assert end['complete'] and all(sha(ROOT/k)==v for k,v in h['source'].items())
 with ProcessPoolExecutor(len(h['ids'])) as ex:r=list(ex.map(worker,[(i,out) for i in h['ids']]))
 for a,b in zip(r,end['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(out/'audit.json',dict(complete=True,sources=r,shards={p.name:sha(p) for p in sorted(out.glob('source_*.npz'))}));print([j['counts'] for j in r])

