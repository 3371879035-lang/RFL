from run_b import *
from extract417 import basecheck,verify_trip,steps
def stored(dp):
 R={};M={};P0={};ct=Counter()
 with gzip.open(dp/'native.jsonl.gz','rt',encoding='utf8') as f:
  for ix,line in enumerate(f):
   a=json.loads(line);k,stage,tag=a[:3]
   if tag in ('ref','episode','edit','whole'):
    assert (k,a[3]) not in R;R[k,a[3]]=a,ix;ct.update(episodes=1,steps=steps(a))
    if tag in ('ref','edit','whole'):ct[{'ref':'refs','edit':'conditional_edits','whole':'whole_programs'}[tag]]+=1
   elif tag in ('first414','respond414','nominate414','lock414','issue_B'):M[k,tag,a[3]]=a,ix
   elif tag in ('probe_b','confirm_b','prelocked_b','lock_b','seal_b'):
    key=k,tag,a[3];assert key not in P0;P0[key]=a,ix
 return R,M,P0,ct
def worker(arg):
 i,out,wire=arg;net=ProbeNet(weights(False));head=Reader(B/'fit1'/'head.npz');N=base_net();md,_=front(i);ct=Counter();pc=Counter();bill=Counter();items=[];oldids=set()
 for dd in (D/'practice1'/'capture'/str(i)).glob('*_practice/public_before.npz'):
  with np.load(dd) as zz:oldids.update(int(v) for k in 'UT' for v in zz[k+'_ids'])
 for dd in (D/'exam1'/'capture'/str(i)).glob('*_blind/public_before.npz'):
  with np.load(dd) as zz:oldids.update(int(v) for k in 'UT' for v in zz[k+'_ids'])
 for d in sorted((out/'capture'/str(i)).glob('*_blind')):
  w=int(d.name.split('_')[0]);R,M,marks,physical=stored(d);pc.update(physical)
  for k in 'UT':
   with np.load(d/'public_before.npz') as z:
    reach=rg_b(i,k,w,wire).permutation(np.flatnonzero(z[k+'_reach']))[:8 if wire else 24];ids=z[k+'_ids'][reach].tolist()
   rows=read(d/(k+'_rows.json'));assert [r['rt'] for r in rows]==ids and [r['h'] for r in rows]==reach.tolist() and not oldids.intersection(ids)
   seal,seali=marks[k,'seal_b',w];assert seal[4]==[[r['h'],r['locks']] for r in rows if 'q' in r]
   for r in rows:
    h=r['h'];bt=basecheck(R,M,k,r,N);ct.update(ordinary=1,failed=r['failed']);a,ia=R[k,r['first'][0]];rf,ir=R[k,r['first'][1]];bill['ordinary']+=steps(a)+steps(rf)
    if bt is None:assert (k,'probe_b',h) not in marks and 'holds' not in r;continue
    ps,cx,x,ik,bs=bt;assert Context(a[9],r['g'],r['opts'],*md[k]).q==r['q'];ro,px,c,m,q=issue(r,cx,x,ps,net);tar=targets(r);p=q['probe'];mp,ip=marks[k,'probe_b',h];mc,ic=marks[k,'confirm_b',h];mh,ih=marks[k,'prelocked_b',h];mf,il=marks[k,'lock_b',h];assert ik<ip<ic<ih<il<seali and q==mp[4]==r['probe_b']
    ds=verify_trip(R,k,r,r['d'],ps,3,ip,ic,'probe_b');evv=entry(r['d'],p,'event');j=q['route'][evv[q['channel']]];assert set(ds)=={p} and j==mc[4]==r['nom']
    cs=verify_trip(R,k,r,r['cf'],ps,4,ih,il,'confirm_b');assert set(cs)=={tar[j]};ret,vh,vr=decisions(net,head,r,ro,px,c,m,q,r['d'],r['cf'],j);assert r['vh']==mh[5]==vh and r['vr']==mf[5]==vr and ret['hidden']==mh[4] and ret==r['locks']==mf[4]
    ys=r['holds'];assert len(ys)==16
    for t,y in enumerate(ys,8):assert set(verify_trip(R,k,r,y,ps,t,seali,10**20,'held_b'))==set(tar)
    u=np.array([[entry(y,p)[1] for p in tar] for y in ys]);g=np.array([[entry(y,p)[2] for p in tar] for y in ys]);ct.update(eligible=1,supported=r['base']>=0,tickets_per_arm=2);bill.update(base=bs,extra=sum(ds.values())+sum(cs.values()));items.append(dict(i=i,k=k,w=w,h=h,rt=r['rt'],initial=r['base'],targets=tar,nom=j,cf=rec(r['cf'],tar[j])[:3],locks=ret,vh=vh,vr=vr,U16=u.sum(0).tolist(),G16=g.sum(0).tolist(),halves=[u[:8].sum(0).tolist(),u[8:].sum(0).tolist()],common_extra_steps=sum(ds.values())+sum(cs.values())))
 p=out/'stored'/f'{i}.json.gz'
 with gzip.open(p,'xt',encoding='utf8',compresslevel=1) as f:f.write(encode_json(items))
 return dict(i=i,counts=ct,physical=pc,bill=bill,shard=sha(p))
if __name__=='__main__':
 o=B/sys.argv[1];s=read(o/'start.json');end=read(o/'exit.json');assert end['complete'] and all(sha(B/n)==v for n,v in s['hash'].items()) and s['head']==sha(B/'fit1'/'head.npz');(o/'stored').mkdir()
 with ProcessPoolExecutor(len(s['ids'])) as ex:rs=list(ex.map(worker,[(i,o,s['wire']) for i in s['ids']]))
 for r,x in zip(rs,end['workers']):assert r['counts']==x['counts'] and r['physical']==x['physical']
 dump(o/'audit.json',dict(complete=True,workers=rs));print('new-stream decisions reconstructed',[(r['i'],r['counts']['eligible']) for r in rs])

