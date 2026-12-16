from pathlib import Path
import sys,os
H=Path(__file__).resolve().parent;P=H.parent/'practice_value_v442';sys.path.insert(0,str(P))
from engine442 import e,f,np,rd,wr,enc,dig,hashlib,json,time,gzip,Counter,ProcessPoolExecutor,Library,Expert,source_law,single,mode,PAIRS,SOURCE,COMMON,B,VAL,fullq,sg,issue,clear,hh,Board,P0
from world441 import Live
ED=((0,1,0),(2,3,0),(0,2,1),(1,3,1));LAG=tuple(range(1,7));QUERY=[(a,b,j,l) for a,b,j in ED for l in LAG];GAM=np.array([-1.,0.,.5,1.,2.]);SEED=44317021
def descriptor(qi,rules):
 a,b,j,l=QUERY[qi];t=int(rules[j][0]);return a,b,t,min(14,t+l)
def make_delta(la,lb,ad,bd,ao,bo):
 return [int(la),int(lb),int(ad is not None and bd is not None and ad!=bd),*([int(y)-int(x) for x,y in zip(ao[1:9],bo[1:9])] if la and lb else [0]*8)]
def da_raw(t,pos,l,r):
 la=pos<len(l['tr']);lb=pos<len(r['tr']);ad=l['tr'][t][2] if len(l['tr'])>t else None;bd=r['tr'][t][2] if len(r['tr'])>t else None
 return make_delta(la,lb,ad,bd,l['tr'][pos][0] if la else [],r['tr'][pos][0] if lb else [])
def realpair(board,tape,qi,rules):
 a,b,t,end=descriptor(qi,rules);left=Live(board,tape,a);right=Live(board,tape,b);left.go(end);right.go(end);ad=left.s.did[t] if t<len(left.s.did) else None;bd=right.s.did[t] if t<len(right.s.did) else None
 v=make_delta(left.s.e.live,right.s.e.live,ad,bd,left.public.get(end,[]),right.public.get(end,[]));return np.asarray(v),len(left.s.sub)+len(right.s.sub),[left.proof(),right.proof()]
def batch(roads,rules,codec,base,g):
 # Raw public complete paths are used only to prepare anonymous old experience, never to see the tail of a live partial probe.
 T=len(roads);ob=np.zeros((T,4,15,8),'i2');act=np.full((T,4,15),-1,'i2');lens=np.empty((T,4),'i2');rf=np.empty(T,'i2');val=np.empty((T,4),'i1')
 for j,raw in enumerate(roads):
  rf[j]=raw['ref']['steps']
  for v in range(4):
   c=raw['ctrl'][str(v)];tr=c['tr'];ls=len(tr);lens[j,v]=ls;ob[j,v,:ls]=[k[0][1:9] for k in tr];act[j,v,:ls]=[k[2] for k in tr];val[j,v]=f.effect(c['bit'],raw['ref']['bit'],g)
 n=np.minimum(9,lens);use=np.arange(5,9)<n[...,None];dd=ob[:,:,5:9]-ob[:,:,4:8];den=np.maximum(1,use.sum(-1));F=[n[...,None]/9,(dd*use[...,None]).sum(2)/den[...,None]]
 for a in range(4):
  m=use&(act[:,:,4:8]==a);d=m.sum(-1);F.extend([(d/den)[...,None],(dd*m[...,None]).sum(2)/np.maximum(1,d)[...,None]])
 f0=np.concatenate(F,axis=-1).astype('f4');pr=((f0-base)/codec.fs)@codec.axes/codec.es;tok=((pr[...,None,:]-codec.centers)**2).sum(-1).argmin(-1);idx=np.arange(1,T,2);z=np.stack([tok[:,b]*5+val[:,b]-val[:,a]+2 for a,b in PAIRS],-1)[idx]
 d=[];price=[]
 for qi in range(len(QUERY)):
  a,b,t,stop=descriptor(qi,rules);i=np.arange(0,T,2);la=lens[i,a]>stop;lb=lens[i,b]>stop;flag=(lens[i,a]>t)&(lens[i,b]>t)&(act[i,a,t]!=act[i,b,t]);d.append(np.c_[la,lb,flag,(ob[i,b,stop]-ob[i,a,stop])*(la&lb)[:,None]]);price.append(np.minimum(lens[i,a],stop)+np.minimum(lens[i,b],stop))
 ds=np.stack(d,1).astype('i2');c=np.stack(price,1).mean(0);fc=np.stack([rf+lens[:,a]+lens[:,b] for a,b in PAIRS],-1)[idx].mean(0)
 for qi in (0,4,13,23):
  a,b,t,stop=descriptor(qi,rules);assert ds[0,qi].tolist()==da_raw(t,stop,roads[0]['ctrl'][str(a)],roads[0]['ctrl'][str(b)])
 assert np.array_equal(f0[0,3],f.fromctrl(roads[0]['ctrl']['3']));return z.astype('u1'),ds,c.astype('f4'),fc.astype('f4')
def build(i):
 lib=Library();rows=[];o=H/'bank';meta=rd(P/'practice'/f'exit_{i}.json');p=P/'practice'/f'raw_{i}.jsonl.gz';assert dig(p)==meta['raw']
 with gzip.open(p,'rb') as fp:
  for line in fp:
   tag,v=json.loads(line)
   if tag=='case':s=v;rs=[[],[]];base=lib.codec.base(s['x'])
   elif tag=='future':b,t,raw=v;assert t==64+len(rs[b]);rs[b].append(raw)
   elif tag=='end':
    assert v==s['root'] and list(map(len,rs))==[32,32];out=[batch(t,s['r'],lib.codec,base,s['g']) for t in rs];rows.append(dict(rt=v,x=s['x'],z=[r[0] for r in out],D=[r[1] for r in out],qc=[r[2] for r in out],fc=[r[3] for r in out]))
 q=o/f'part_{i}.npz';assert not q.exists();np.savez_compressed(q,**{k:np.asarray([r[k] for r in rows]) for k in rows[0]});return dict(i=i,cases=len(rows),sha=dig(q),source=meta['raw'])
def main():
 o=H/'bank';o.mkdir();wr(o/'start.json',dict(utc=time.time(),protocol=dig(H/'PROTOCOL.md'),model=dig(H/'MODEL.md'),code=dig(Path(__file__)),practice_only=dig(P/'practice'/'done.json')))
 with ProcessPoolExecutor(8) as pp:rs=list(pp.map(build,range(8)))
 wr(o/'done.json',dict(utc=time.time(),shards=rs));print(enc([r['cases'] for r in rs]),flush=True)
if __name__=='__main__':main()

