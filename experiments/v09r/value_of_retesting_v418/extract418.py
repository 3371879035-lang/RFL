from source418 import *
from raw414 import load,uc
from extract417 import basecheck,verify_trip
def fresh(R,k,r,ids,ps,t,lo,stage):
 b,ib=R[k,ids[0]];rf,ir=R[k,ids[1]];assert b[2]=='episode' and rf[2]=='ref' and lo<ib<ir and b[1]==rf[1]==stage and b[4:6]==rf[4:6]==[r['h'],t];g=r['g'];tar=targets(r);assert {int(s) for s in ids[2]}==set(tar)
 out=[]
 for j in tar:
  a,ia=R[k,int(ids[2][str(j)])];assert ir<ia and a[1]==stage and a[4:7]==b[4:7]
  rules=[r['opts'][ix] for ix in ps[j]]
  if a[2]=='edit':
   assert len(rules)==1 and a[7:10]==list(rules[0]);end=a[11]
  else:
   assert a[2]=='whole' and a[7]==rules;end=a[9]
  out.append(int(uc(end,rf[6][7],g)-uc(b[8],rf[6][7],g)))
 return out
def worker(arg):
 i,out=arg;N=base_net();ct=Counter();ph=Counter();rows=[]
 for dp in sorted((out/'capture'/str(i)).glob('*_practice')):
  w=int(dp.name.split('_')[0]);R,M,n=load(dp);ph.update(n)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    base=basecheck(R,M,k,r,N);ct.update(ordinary=1,failed=r['failed'])
    if base is None:assert 'trials' not in r;continue
    ps,cx,x,ik,_=base;tar=targets(r);rt,px,c=pack(r,cx,x,ps);ts=r['trials'];assert len(ts)==4 and len(r['later'])==12;Z=[];cost=[]
    for t,a in enumerate(ts,3):
     ds=verify_trip(R,k,r,a,ps,t,ik,10**12,'practice18');assert set(ds)==set(tar);Z.append([rec(a,j)+entry(a,j,'event')[:8] for j in tar]);cost.append([ds[j] for j in tar])
    last=max(R[k,s][1] for s in ts[-1]['ids'][2].values());Y=[fresh(R,k,r,a,ps,t,last,'future18') for t,a in enumerate(r['later'],10)];ct.update(eligible=1,supported=r['base']>=0,practice_wholes=8,future_wholes=24);rows.append((rt,px[:2],c,int(r['base']>=0),Z,cost,Y,r['rt'],w,k=='T'))
 names='root px stats inc obs cost Y id wave track'.split();a=dict((s,np.asarray(v,dtype=np.float32 if s in ('root','px','obs') else np.int64 if s=='id' else np.int16)) for s,v in zip(names,zip(*rows)));p=out/f'data_{i}.npz';np.savez_compressed(p,**a);return dict(i=i,counts=dict(ct),physical=dict(ph),sha=sha(p))
if __name__=='__main__':
 out=F/sys.argv[1];s=read(out/'start.json');ex=read(out/'exit.json');assert ex['complete']
 with ProcessPoolExecutor(len(s['ids'])) as pool:rs=list(pool.map(worker,[(i,out) for i in s['ids']]))
 for a,b in zip(rs,ex['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(out/'audit.json',dict(complete=True,workers=rs));print([(r['i'],r['counts']) for r in rs])

