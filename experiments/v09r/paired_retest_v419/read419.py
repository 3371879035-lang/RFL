from source419 import *
from extract418 import fresh
from extract417 import basecheck,verify_trip
from audit416 import frames
def opening(folder,i,k,w,wire,phase,N,M):
 rr,mm,ms,physical=frames(folder,k);dd=read(folder/'records.json');rows=dd['rows'];arrival=[];first={};state={};group=None;ig=None
 for ix,evv in ms:
  tag,*a=evv
  if tag=='arrive19':arrival.append(a[0])
  if tag=='first19':first[a[0]]=ix,a
  if tag=='state19':state[a[0]]=ix,a
  if tag=='fund19':ig=ix;group=a[0]
 possible=[]
 for h in (0,1):
  wi=2*w+h;dp=folder.parent/f'{wi:03d}_{phase}';n=6 if wire else 32
  with np.load(dp/'public_before.npz') as v:
   ok=rg19(i,k,wi,wire,phase=='blind').permutation(np.flatnonzero(v[k+'_reach']))[:n];possible.extend((f'{wi}:{a}',int(v[k+'_ids'][a])) for a in ok)
 assert [(u,rows[u]['rt']) for u in arrival]==possible and len(arrival)==len(rows);cards={};ct=Counter();cost=Counter()
 for u in arrival:
  r=rows[u];wi,h=map(int,u.split(':'));R=rr[wi];bt=basecheck(R,mm[wi],k,r,N);ct.update(ordinary=1,failed=r['failed']);aa,ia=R[k,r['first'][0]];rf,ib=R[k,r['first'][1]];cost['ordinary']+=steps(aa)+steps(rf)
  if bt is None:assert 'common19' not in r;continue
  ps,cx,x,il,bs=bt;root,px,stats=pack(r,cx,x,ps);inc=int(r['base']>=0);tar=targets(r);bu=M.prepare(root,px,stats,inc);v0=M.view(bu,inc,[]);s=int(v0['bid'][0].argmax());it,ft=first[u];io,fo=state[u];assert il<it<io<ig and ft[1:3]==[s,tar[s]] and r['side19']==s;np.testing.assert_allclose(ft[3],v0['bid'][0],rtol=3e-6,atol=1e-9);T=r['common19'];ds=verify_trip(R,k,r,T,ps,3,it,io,'common19');assert set(ds)=={tar[s]};o=token(T,tar[s]);v=M.view(bu,inc,[(s,o)]);bb=v['bid'][0].tolist();assert fo[1]==o==r['obs19'] and fo[3]==r['stop19']==int(v['old'][0]);np.testing.assert_allclose([fo[2],r['bid19']],[bb,bb],rtol=3e-6,atol=1e-9)
  cards[u]=dict(ps=ps,root=root,px=px[:2],stats=stats,inc=inc,tar=tar,bu=bu,s=s,o=o,bids=bb,v0=v0,v=v,old=None if inc else oldcard(u,0,r,cx,x,ps));ct.update(eligible=1,supported=inc,opened=1-inc);cost.update(three=bs,common=ds[tar[s]])
 for inc in (0,1):
  us=[u for u,c in cards.items() if c['inc']==inc];rank=sorted((u for u in us if max(cards[u]['bids'])>0),key=lambda u:-max(cards[u]['bids']))[:len(us)//4];assert rank==group[str(inc)];ct['funded'+str(inc)]+=len(rank)
 return rr,ms,dd,group,cards,ct,physical,cost
def extract_worker(arg):
 i,out,wire=arg;N=base_net();M=oldactor(False);ct=Counter();phys=Counter();items=[]
 for folder in sorted((out/'capture'/str(i)).glob('window_*')):
  _,ww,k=folder.name.split('_');w=int(ww);rr,ms,dd,g,cs,n,p,bill=opening(folder,i,k,w,wire,'practice',N,M);ct.update(n);phys.update(p);op=next(line for line,a in ms if a[0]=='practice19');end=next(line for line,a in ms if a[0]=='future19');fund=set(g['0']+g['1']);study=[u for u,d in cs.items() if u in fund or d['inc']];assert study==dd['study'] and dd['funded']==g
  for u in study:
   r=dd['rows'][u];wi=int(u.split(':')[0]);R=rr[wi];d=cs[u];tar=d['tar'];ts=r['paired19'];assert len(ts)==12 and len(r['future19'])==24;O=[];C=[]
   for t,zz in enumerate(ts,4):
    ds=verify_trip(R,k,r,zz,d['ps'],t,op,end,'paired19');assert set(ds)==set(tar);O.append([token(zz,j) for j in tar]);C.append([ds[j] for j in tar])
   Y=[fresh(R,k,r,ids,d['ps'],t,end,'label19') for t,ids in enumerate(r['future19'],24)];items.append((d['root'],d['px'],d['stats'],d['inc'],d['s'],d['o'],O,C,Y,u in fund,r['rt'],w,k=='T'))
  ct.update(study=len(study),paired_wholes=24*len(study),future_wholes=48*len(study))
 names='root px stats inc first receipt O cost Y fund id window track'.split();ss=dict((n,np.array(a,dtype=np.float32 if n in ('root','px') else np.int64 if n=='id' else np.int16)) for n,a in zip(names,zip(*items)));f=out/f'data_{i}.npz';np.savez_compressed(f,**ss);return dict(i=i,counts=ct,physical=phys,sha=sha(f))
if __name__=='__main__':
 o=P19/sys.argv[1];s=read(o/'start.json');e=read(o/'exit.json');assert e['complete'] and all(h==sha(P19/n) for n,h in s['versions'].items())
 with ProcessPoolExecutor(len(s['ids'])) as pp:rs=list(pp.map(extract_worker,[(i,o,s['wire']) for i in s['ids']]))
 for a,b in zip(rs,e['workers']):assert a['counts']==b['counts'] and a['physical']==b['physical']
 dump(o/'audit.json',dict(complete=True,workers=rs));print([(r['i'],r['counts']) for r in rs])

