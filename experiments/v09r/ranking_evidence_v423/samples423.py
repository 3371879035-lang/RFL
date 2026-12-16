from source423 import *
from actor423 import prep,ranks
def job(arg):
 tag,i,src,trace,dest=arg;r=next(k for k in read(trace/'done.json')['workers'] if k['i']==i);f=src/f'data_{i}.npz';t=trace/f'p_{i}.npz';assert sha(f)==r['oldsha'] and sha(t)==r['sha']
 B=Bank(P22/'bank'/'memory.npz');Yh=np.load(P23/'bank'/'halves.npz')['Y'];M=oldactor(False);C=learned(False);R=loader(False);ws=weights421(False);rr=[];n=0
 with np.load(f) as z,np.load(t) as zz:
  tr=zz['X'];sd=z['first'];Y=z['Y'];O=z['O'];fund=z['fund'];inc=z['inc'];win=z['window'];track=z['track'];ids=z['id']
  for a in range(0,len(ids),128):
   sl=slice(a,a+128);pp=parents(M,C,R,ws,B,z['root'][sl],z['px'][sl],z['stats'][sl],inc[sl],sd[sl],z['receipt'][sl])
   for ii,p in enumerate(pp):
    k=a+ii;order=[sd[k],1-sd[k]];target=Y[k][:,order];yt=target.mean(0);ht=ranks(np.stack([target[:12].mean(0),target[12:].mean(0)])).mean(0);obs=D[O[k,6:12][:,order]];test=features(tr[k,6:12][:,order,:],B.features,B.cuts);seen={}
    for j in range(3):
     tok=int(O[k,j,p['J']]);x=tr[k,j,p['J']];kx=(tok,x.tobytes())
     if kx not in seen:
      b=prep(B,Yh,p,tok,x,int(inc[k]));fs=[]
      for rules in (b['rules'],[b['oldrule']]*2):
       hit=np.stack([apply(test[:,q],rules[q]) for q in (0,1)],1);fs.append(np.eye(10)[hit.astype(int)*5+obs].mean(0)); 
      seen[kx]=[b[jj] for jj in ('x','A','pi','U','rank','incident')]+fs+[b['base'],max(p['h'][b['v']],p['l'][b['v']])]
     rr.append(seen[kx]+[yt,ht,ids[k],win[k],track[k],inc[k],fund[k]]);n+=1
 f=dest/f"s_{i}.npz";names='x A pi U rank incident F Fo base hp Y H id w tr inc fund'.split();vv={j:np.asarray(d,dtype=np.int64 if j=='id' else np.int16 if j in ('w','tr','inc','fund','base') else np.float32) for j,d in zip(names,zip(*rr))};np.savez_compressed(f,**vv);return dict(i=i,anchors=n,roots=n//3,src=r['oldsha'],trace=r['sha'],sha=sha(f))
if __name__=='__main__':
 tag=sys.argv[1];out=P23/('sample_'+tag);out.mkdir();wire=tag=='wire';src=P22/'wire_practice' if wire else (P22 if tag=='old' else P23)/'practice1';tr=P22/'trace_wire' if wire else (P22 if tag=='old' else P23)/'trace_new';ids=[r['i'] for r in read(tr/'done.json')['workers']];t=time.monotonic()
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(job,[(tag,i,src,tr,out) for i in ids]))
 dump(out/'done.json',dict(complete=True,workers=rs,wall=time.monotonic()-t,source=sha(src/'audit.json'),trace=sha(tr/'done.json'),versions={k:sha(P23/k) for k in ['MODEL.md','actor423.py','samples423.py']}));print([(r['i'],r['roots']) for r in rs])
