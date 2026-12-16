from world447 import *
def job(i):
 o=ROOT/'random_practice';srcdir=ROOT/'trial';mr=rd(srcdir/f'exit_{i}.json');dp=srcdir/f'data_{i}.npz';assert dig(dp)==mr['npz']
 with np.load(dp) as f:D=dict(f)
 ref=[];oldcount=0
 with gzip.open(srcdir/f'raw_{i}.jsonl.gz','rb') as f:
  for line in f:
   if line.startswith(b'["case"'):_,src=json.loads(line);ref.append([src['root'],[],src])
   elif line.startswith(b'["own_design"'):
    _,(b,k,d,_,_,_)=json.loads(line);ref[-1][1].append((b,k,d,oldcount));oldcount+=1
 assert oldcount==len(D['rt']);rng=np.random.default_rng(4476899+2371*i);ct=Counter();rp=o/f'raw_{i}.jsonl.gz';n=0;rows=[]
 with gzip.open(rp,'xt',encoding='utf8',compresslevel=1) as f:
  for src,boards in cases447(i,'trial',o,ct):
   rt=src['root'];assert rt==ref[n][0] and json.loads(enc(src))==ref[n][2];f.write(enc(['case',[n,rt]])+'\n');side=source_law(rt)
   for b,k,old,j in ref[n][1]:
    assert [rt,b,k,old]==[D[x][j] for x in ('rt','b','k','d')];rand=int(rng.integers(5));I=int(D['inc'][j]);V=int(D['V'][j]);f.write(enc(['uniform',[b,k,rand,j,I,V]])+'\n')
    if old==rand:
     u,dy,c=D['a'][j],int(D['sa'][j]),int(D['ca'][j]);f.write(enc(['reuse',[j,mr['raw']]])+'\n');ct['exact_shared_receipts']+=1
    else:
     p=pairproof(boards[side^b],stamp(50,rand,src['r']),I,V);u,dy,c=feature(p,I,V,src['r'],src['g']);f.write(enc(['new',[src['r'],src['g'],p]])+'\n');ct['new_receipts']+=1;ct['added_steps']+=c
    ct['charged_design_steps']+=c;rows.append((rand,u,dy,c));assert len(rows)==j+1
   n+=1;f.write(enc(['end',rt])+'\n')
 assert len(ref)==n and len(rows)==len(D['rt']);D.update(d=np.array([v[0] for v in rows]),a=np.stack([v[1] for v in rows]),sa=np.array([v[2] for v in rows]),ca=np.array([v[3] for v in rows]),pi=np.full(D['pi'].shape,.2),best=np.full_like(D['best'],-1));dst=o/f'data_{i}.npz';np.savez_compressed(dst,**D);z=dict(i=i,n=len(rows),ct=ct,old=mr['npz'],raw=dig(rp),npz=dig(dst));wr(o/f'exit_{i}.json',z);return z
def main():
 o=ROOT/'random_practice';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),paired=dig(ROOT/'trial'/'done.json'),files={k:dig(ROOT/k) for k in ('dose_collect447.py','DOSE.md','world447.py')}))
 with ProcessPoolExecutor(8) as ex:rs=list(ex.map(job,range(8)))
 z=dict(utc=time.time(),shards=rs);wr(o/'done.json',z);print(enc(sum((Counter(s['ct']) for s in rs),Counter())),flush=True)
if __name__=='__main__':main()
