from common440 import *
def former_field(i):
 src=OLD/'field'/f'run_{i}.jsonl.gz';assert dig(src)==rd(OLD/'field'/f'exit_{i}.json')['sha'];lst={n:[] for n in ('id','x','v','r','y','c','z','p')}
 with gzip.open(src,'rb') as fp:
  for tag,row in raw_rows(fp):
   if tag=='case':q,_,v=row;rr=[];yy=[];pp=[];ss=[];cc=[]
   if tag=='held':
    raw,ed,codes=row;t=raw['t'];assert t==40+len(rr)+len(ss)
    if t<48:
     y=codes[v-1];rr.append(visible(q['r'],raw,v,y));yy.append(y);pp.append(raw['ref']['steps']+len(raw['ctrl']['0']['tr'])+len(raw['ctrl'][str(v)]['tr']))
    else:
     z,p=panel(q,raw,codes);ss.append(z);cc.append(p)
   if tag=='end':
    assert len(rr)==8 and len(ss)==40 and row==q['root'];vals=[row,q['x'],v,rr,yy,pp,ss,cc]
    for k,x in zip(lst,vals):lst[k].append(x)
 f=W/'history'/f'lastfield_{i}.npz';assert not f.exists();np.savez_compressed(f,**{k:np.asarray(v,('i8' if k=='id' else 'f4' if k in ('x','r') else 'i2')) for k,v in lst.items()})
 return dict(i=i,n=len(lst['id']),sha=dig(f),source=dig(src))
def main():
 o=W/'history';o.mkdir();wr(o/'start.json',dict(utc=time.time(),protocol=dig(W/'PROTOCOL.md'),model=dig(W/'MODEL.md')))
 with ProcessPoolExecutor(8) as p:s=list(p.map(former_field,range(8)))
 wr(o/'done.json',dict(shards=s,utc=time.time()));print([r['n'] for r in s],flush=True)
if __name__=='__main__':main()

