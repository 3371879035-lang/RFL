"""Stored event audit. No sim, no optimisation and no future feedback to the policy."""
from base433 import *
from native433 import ROOT,WINS
from raw414 import steps
import learn433 as learn
def parse(p,k):
 raw={};marks=[];ct=Counter();tapes={}
 with gzip.open(p,'rb') as F:
  for line,x in enumerate(F):
   a=json.loads(x)
   if a[0]=='m':marks.append((line,a[1:]));continue
   assert a[0]=='n';wave,r=a[1:];assert k==r[0];tag=r[2]
   if tag=='tape':tapes[wave,r[3],r[4]]=(line,r[6]);continue
   if tag not in ('episode','ref','edit','whole'):continue
   key=(wave,r[3]);assert key not in raw;raw[key]=(r,line);ct.update(episodes=1,steps=steps(r))
   if tag!='episode':ct[{'ref':'refs','edit':'conditional_edits','whole':'whole_programs'}[tag]]+=1
 return raw,marks,ct,tapes
def getparts(R,w,r,raw,pair,tn,stage,lo,hi):
 b,lb=R[w,raw[0]];rf,lr=R[w,raw[1]];assert lo<lb<lr<hi and b[2]=='episode' and rf[2]=='ref' and b[1]==rf[1]==stage and b[4:6]==rf[4:6]==[r['h'],tn];assert set(raw[2])==set(map(str,pair));ps=programs(r['opts']);vals=[];obs=[];bill=steps(b)+steps(rf)
 for j in pair:
  v,l=R[w,raw[2][str(j)]];rules=[r['opts'][n] for n in ps[j]];assert lr<l<hi and v[1]==stage and v[4:7]==b[4:7];assert (v[2]=='edit' and rules==[v[7:10]]) or (v[2]=='whole' and rules==v[7]);g=r['g'];ref=rf[6][7];bb=b[8];ee=endbit(v)
  # Calculate the two actual endpoint components separately rather than using the model's prediction.
  keep=lambda x:int(bool((x & ~ref) & g) and not(ref & ~x));loss=lambda x:int(bool(ref & ~x));dg=keep(ee)-keep(bb);dc=loss(ee)-loss(bb);vals.append([dg-dc,dg,dc]);obs.append(v);bill+=steps(v)
 return vals,b[8],obs,bill
def decisions(v):return np.argmax(np.concatenate((np.zeros((*v.shape[:-1],1)),v),-1),-1)
def each(i):
 o=ROOT;sel=learn.read(HERE/'fit'/'done.json')['selected'];model=learn.Deploy(HERE/'fit'/sel['file']);B=loadall()[0];ct=Counter();pc=Counter();fc=Counter();bill=Counter();out=[];allroots=set()
 for w in range(WINS):
  for k in 'UT':
   fd=o/'capture'/str(i)/f'window_{w}_{k}';p=read(fd/'prefix.json');z=read(fd/'observation.json');r0,m0,c0,t0=parse(fd/'prefix.jsonl.gz',k);rr,m,c,tapes=parse(fd/'future.jsonl.gz',k);pc.update(c0);fc.update(c)
   md=lambda name:[(l,a[1:]) for l,a in m if a[0]==name];fix=md('sealed_weights');assert len(fix)==1 and fix[0][1]==[sel['sha']];locks=md('lock_before_evaluation');assert len(locks)==1 and locks[0][1][0]==z['locked'];end=md('end')[0][0];lock=locks[0][0];ticket={a[0]:(l,a[1]) for l,a in md('contingent_prediction')};ob={a[0]:(l,a[1:]) for l,a in md('paired_read')};assert set(ticket)==set(ob)==set(z['locked'])==set(z['runs'])=={e['u'] for e in p['eligible']};assert max([t[0] for t in ticket.values()]+[0])<min([t[0] for t in ob.values()]+[lock]);assert not set(rr).intersection(r0)
   staged=[(l,a[1]) for l,a in m0 if a[0]=='pre_two_ties'];assert len(staged)==1 and staged[0][1]==p['screen'];preline=staged[0][0];marks={a[1]:(l,a[2]) for l,a in m0 if a[0]=='two_real_receipts'};want=[]
   allroots.update(r['rt'] for r in p['rows'].values())
   for u,(sv,pair,q) in p['screen'].items():
    r=p['rows'][u];wave=int(u.split(':')[0]);assert r['failed'] and r['base']==-1;lo=preline;observations=[]
    for t in (6,7):
     a,b,v,n=getparts(r0,wave,r,r[f't{t}'],pair[:1],t,f'tie{t}_433',lo,marks[u][0]);lo=max(r0[wave,si][1] for si in r[f't{t}'][2].values());observations.append([b,endbit(v[0]),a[0][0]])
    assert marks[u][1]==observations
    if observations[0][-1]==observations[1][-1]==0:want.append(u)
   assert want==[e['u'] for e in p['eligible']]
   for e in p['eligible']:
    u=e['u'];r=p['rows'][u];wave=int(u.split(':')[0]);pair=e['pair'];sv,pair0,q=p['screen'][u];assert (sv,pair,q)==(e['sv'],pair0,e['q']) and e['two']==marks[u][1] and e['root']==r['rt'] and e['g']==r['g'];l,plan=ticket[u];ol,wire=ob[u];assert l<ol<lock and e['random_j']==public_coin(i,w,k,u,4335)%24
    tr=r0[wave,r['first'][0]][0][9];ps0=programs(r['opts']);cx,px=encode(tr,r['g'],r['opts'],ps0);xr,pa,ss=pack(r,cx,px,ps0);dd=dict(root=xr,px=pa[:2],stats=ss,s=r['side19'],o=r['obs19'],inc=0);ex=learn.feat(emb1(B,dd),r['g'],q,*e['two'][0][:2],*e['two'][1][:2]);np.testing.assert_allclose(ex,e['x'],atol=1.e-6,rtol=1.e-6)
    check=model.plan(np.array(e['x'],'f4'),e['random_j']);assert plan==check
    assert np.allclose(np.sum(plan['h0'],1),1);ordinary_ct=np.zeros((2,2),int);ordinary_ct[0,0]+=2
    for stg in ('one','two','three','common19','t4','t5'):
     for jj,ss in r[stg]['y'].items():
      if int(jj) in pair:ordinary_ct[pair.index(int(jj))]+=[1,int(ss[1])]
    assert np.array_equal(ordinary_ct,e['counts'])
    raw,dz,ms=wire;assert z['runs'][u]['raw']==raw and z['runs'][u]['obs']==ms and z['runs'][u]['deltas']==dz
    assert l<tapes[wave,r['h'],8][0]<ol;v,b,rows,cost=getparts(rr,wave,r,raw,pair,8,'paired8_433',l,ol);assert dz==[k0[0] for k0 in v];ii=5*(dz[0]+2)+dz[1]+2
    acts=z['locked'][u]['actions'];ps=z['locked'][u]['belief'];before=np.asarray(plan['h0'][ii]);v0=np.asarray(plan['v0'][ii]);assert acts['masked']==decisions(v0) and np.allclose(before,ps['masked']);oo=ordinary_ct+np.column_stack((np.ones(2,int),dz));assert acts['ordinary']==np.argmax(np.r_[0,oo[:,1]/oo[:,0]])
    views={}
    for s,view in plan['views'].items():
     j=view['j'];st=one(*tracepair(rows[0]),*tracepair(rows[1]),j);assert ms[s]==st;event=st['event'];val=np.array(view['v'][ii][event]);post=np.array(view['h'][ii][event]);assert acts[s]==decisions(val)==view['actions'][ii][event] and np.allclose(post,ps[s]) and np.allclose(post.sum(),1) and np.allclose(np.sum(view['forecast'],1),1)
     if event==3:assert np.allclose(val,v0) and np.allclose(post,before)
     views[s]=dict(j=j,read=st,forecast=view['forecast'],after=post.tolist(),values=val.tolist(),prospective_voi=view['gain'])
    held=[];hhsteps=0;seedhash=[]
    for tn,zz in enumerate(z['runs'][u]['held'],24):
     a,_,_,stepsH=getparts(rr,wave,r,zz,pair,tn,'unseen_433',lock,end);held.append(a);hhsteps+=stepsH;tl,th=tapes[wave,r['h'],tn];assert lock<tl<end;seedhash.append(th)
    assert len(held)==32;bill.update(paired=cost,held=hhsteps);ct.update(cases=1);out.append(dict(root=r['rt'],i=i,k=k,w=w,u=u,sv=sv,g=r['g'],pair=pair,q=q,counts=e['counts'],two=e['two'],observed=dz,acts=acts,prior=plan['p_h'],net_h=before.tolist(),net_values=v0.tolist(),views=views,held=held,paired_steps=cost,held_steps=hhsteps,distinct_tapes=len(set(seedhash)),order=[l,ol,lock,end]))
 assert pc==Counter(read(o/f'exit_{i}.json')['prefix']) and fc==Counter(read(o/f'exit_{i}.json')['paired_and_held']);assert fc['steps']==bill['paired']+bill['held'];np.savez_compressed(o/f'roots_{i}.npz',ids=np.asarray(sorted(allroots),dtype='i8'))
 f=o/f'verified_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8') as wr:wr.write(encode_json(out))
 return dict(i=i,n=len(out),sha=sha(f),prefix=pc,post=fc,bills=bill,all_roots=len(allroots))
if __name__=='__main__':
 ex=read(ROOT/'exit.json');assert ex['complete'];ti=time.monotonic()
 with ProcessPoolExecutor(8) as pool:parts=list(pool.map(each,range(8)))
 live=np.unique(np.concatenate([np.load(ROOT/f'roots_{i}.npz')['ids'] for i in range(8)]));hist=learn.loadgroup('DRC')['ids'];assert not np.intersect1d(live,hist).size
 dump(ROOT/'audit.json',dict(complete=True,seconds=time.monotonic()-ti,field_roots=len(live),history_roots=len(hist),overlap=0,workers=parts,implementation=sha(Path(__file__))))
