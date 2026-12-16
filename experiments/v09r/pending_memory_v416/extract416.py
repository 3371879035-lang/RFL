from shared416 import *
from raw414 import load,verify
from card416 import initial,rec,entry
def check_tour(R,k,r,z,ps,t,lo,hi,stage):
 d=verify(R,k,r,z,ps,t,lo,hi,stage);b=R[k,z['ids'][0]][0][9]
 for s,sid in z['ids'][2].items():
  v=R[k,sid][0];tr=v[12] if v[2]=='edit' else v[10]
  assert z['loc'][s]==local(b,tr,z['fire'][s])
 return d
def basecheck(R,M,k,r,N):
 h=r['h'];g=r['g'];b,ix=R[k,r['first'][0]];ref,ir=R[k,r['first'][1]];assert M[k,'issue_B',h][1]<ix<ir and b[4:6]==ref[4:6]==[h,-1] and bool(b[8]&g)!=r['failed']
 if 'q' not in r:assert (k,'first414',h) not in M;return None
 mq,iq=M[k,'first414',h];ma,ia=M[k,'nominate414',h];mb,ib=M[k,'respond414',h];mk,ik=M[k,'lock414',h]
 q,a,z=r['q'],r['a'],r['b'];assert ir<iq<ia<ib<ik and mq[4]==q and ma[4]==r['f'] and mb[4]==z and mk[4]==r['base']
 ps=programs(r['opts']);cx,x=encode(b[9],g,r['opts'],ps);o1,o2,o3=r['one'],r['two'],r['three'];g0=check_tour(R,k,r,o1,ps,0,iq,ia,'first');g1=check_tour(R,k,r,o2,ps,1,ia,ib,'second');g2=check_tour(R,k,r,o3,ps,2,ib,ik,'third');assert set(g0)=={q} and set(g1)=={a} and set(g2)=={z}
 f=N.propose(cx,x,q,symbol(entry(o1,q)));assert f['a']==a and f['pre']==r['f']['pre'] and f['other']==r['f']['other'] and list(f['route'])==r['f']['route'] and int(f['route'][symbol(entry(o2,a))])==z
 for key in ('mass','gap','value','information'):np.testing.assert_allclose(f[key],r['f'][key],rtol=1e-6,atol=1e-6)
 assert samekeep(q,entry(o1,q)[1],a,entry(o2,a)[1],z,entry(o3,z)[1])==r['base']
 return ps,cx,x,ik,g0[q]+g1[a]+g2[z]
def worker(arg):
 i,out=arg;N=base_net();ct=Counter();pc=Counter();rows=[]
 for dp in sorted((out/'capture'/str(i)).glob('*_practice')):
  w=int(dp.name.split('_')[0]);R,M,phys=load(dp);pc.update(phys)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    b=basecheck(R,M,k,r,N);ct.update(ordinary=1,failed=r['failed'])
    if b is None:continue
    ct['eligible']+=1;ps,cx,x,ik,_=b
    if r['base']>=0:assert 'paired' not in r;continue
    menu=[r['f']['pre'],r['f']['other']];mk,il=M[k,'teach414',r['h']];assert mk[4]==menu and ik<il;allrec=[]
    for tt,t in enumerate(r['paired'],3):
     assert set(check_tour(R,k,r,t,ps,tt,il,10**16,'training'))==set(menu);allrec.append([rec(t,j) for j in menu])
    assert len(allrec)==12;base,stats=initial(cx,x,r);arr=np.array(allrec,'float32');rows.append((base,stats,arr[:4],arr[4:,:,1],r['rt'],w));ct.update(opened=1,pilot=8,judgment=16)
 B,C,O,Y,ID,W=zip(*rows);np.savez_compressed(out/f'practice_{i}.npz',base=np.array(B),stats=np.array(C,'int16'),obs=np.array(O),judges=np.array(Y),ids=np.array(ID),waves=np.array(W));return dict(i=i,counts=ct,physical=pc)
if __name__=='__main__':
 out=P/sys.argv[1];h=read(out/'start.json');end=read(out/'exit.json');assert end['complete'] and all(sha(P/k)==v for k,v in h['hashes'].items())
 with ProcessPoolExecutor(len(h['ids'])) as ex:rs=list(ex.map(worker,[(i,out) for i in h['ids']]))
 for r,s in zip(rs,end['workers']):assert r['counts']==s['counts'] and r['physical']==s['physical']
 dump(out/'audit.json',dict(complete=True,sources=rs,shards={f.name:sha(f) for f in sorted(out.glob('practice_*.npz'))}));print([r['counts'] for r in rs])

