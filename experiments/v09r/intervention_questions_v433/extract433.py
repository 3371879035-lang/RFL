from base433 import *
def part(arg):
 name,i=arg;src={'D':PD,'R':P25,'C':P23}[name]/'practice1';p=src/f'data_{i}.npz';aud=read(src/'audit.json');assert sha(p)==next(w['sha'] for w in aud['workers'] if w['i']==i)
 with np.load(p) as f:z={s:f[s] for s in ('id','track','window','first','root','px','stats','receipt','inc','Y')}
 E=embed(loadall()[0],z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);n=len(E);V=np.empty((n,24,2,3),np.int8);Z=np.empty((n,24,3),np.uint8);M=np.empty((n,24,24),np.uint8);G=np.empty(n,np.uint8);ix=0
 for fd in sorted((src/'capture'/str(i)).glob('window_*')):
  _,wi,k=fd.name.split('_');r0=read(fd/'records.json');raw={}
  with gzip.open(fd/'chronology.jsonl.gz','rb') as fh:
   for line in fh:
    if b'"label19"' not in line[:96]:continue
    _,wa,a=json.loads(line)
    if a[1]=='label19' and a[2] in ('episode','ref','edit','whole') and 24<=a[5]<48:raw[wa,a[3]]=a
  for u in r0['study']:
   r=r0['rows'][u];wa=int(u.split(':')[0]);ta=targets(r);s=int(z['first'][ix]);g=r['g'];G[ix]=g;assert r['rt']==z['id'][ix] and z['window'][ix]==int(wi) and z['track'][ix]==int(k=='T') and len(r['future19'])==24
   for t,(bs,rs,ss) in enumerate(r['future19']):
    b=raw[wa,bs][8];ref=raw[wa,rs][6][7];a,d=[raw[wa,ss[str(ta[j])]] for j in (s,1-s)];Z[ix,t]=[b,endbit(a),endbit(d)];M[ix,t]=all_reads(*tracepair(a),*tracepair(d))
    for h,(pos,evt) in enumerate(zip((s,1-s),(a,d))):
     ee=endbit(evt);gg,c=splitutility(b,ref,ee,g);v=uc(ee,ref,g)-uc(b,ref,g);assert gg-c==v==z['Y'][ix,t,pos];V[ix,t,h]=[v,gg,c]
   ix+=1
 assert ix==n;out=HERE/'data'/f'{name}{i}.npz';np.savez_compressed(out,ids=z['id'],E=E.astype('f4'),goal=G,V=V,Z=Z,M=M);return dict(group=name,i=i,n=n,source=sha(p),sha=sha(out))
if __name__=='__main__':
 (HERE/'data').mkdir();t=time.monotonic()
 with ProcessPoolExecutor(8) as pool:
  rs=[]
  for r in pool.map(part,[(s,i) for s in 'DRC' for i in range(8)]):
   rs.append(r);print(r['group'],r['i'],r['n'],flush=True)
 dump(HERE/'data'/'bound.json',dict(complete=True,workers=rs,seconds=time.monotonic()-t,code=sha(Path(__file__)),protocol=sha(HERE/'PROTOCOL.md')))
