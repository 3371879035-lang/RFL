from source422 import *
from actor422 import Bank,apply,features
from parent422 import parents,incident,D
def job(arg):
 i,src,dest,tag=arg;M=oldactor(False);C=learned(False);R=loader(False);ws=weights421(False);bank=Bank(P22/'bank'/'memory.npz');meta=next(w for w in read(P22/('trace_'+tag)/'done.json')['workers'] if w['i']==i);pn=P22/('trace_'+tag)/f'p_{i}.npz';fn=src/f'data_{i}.npz';assert sha(pn)==meta['sha'] and sha(fn)==meta['oldsha'];records=[]
 with np.load(fn) as z,np.load(pn) as pxs:
  PX=pxs['X'];r=z['root'];px=z['px'];inc=z['inc'];s=z['first'];o=z['receipt'];ct=z['stats'];O=z['O'];Y=z['Y'].mean(1)
  for st in range(0,len(r),128):
   sl=slice(st,st+128);pp=parents(M,C,R,ws,bank,r[sl],px[sl],ct[sl],inc[sl],s[sl],o[sl]);B=features(PX[sl],bank.features,bank.cuts)
   for jj,p in enumerate(pp):
    ix=st+jj;order=[s[ix],1-s[ix]];j=p['J'];YY=Y[ix,order];Obs=D[O[ix,6:12]][:,order]
    for t in range(3):
     g=incident(bank,p,int(O[ix,t,j]),PX[ix,t,j]);v=[g['context'],g['A'],YY,z['window'][ix],z['fund'][ix],z['inc'][ix],z['id'][ix],g['h'],g['l'],g['own'],g['base'],p['j'],z['track'][ix],len(g['rule']),len(g['alt'])]
     for name,rn in [('mine','rule'),('placebo','alt')]:
      tab=g[name];true=apply(B[jj,6:12][:,order,:],g[rn]);code=true.astype(int)*5+Obs;freq=np.eye(10)[code].mean(0).reshape(2,2,5)
      v.extend((tab['p'],tab['mu'],tab['mv'],tab['m'],freq))
     records.append(v)
 names='X A Y w fund inc id hp lp own base j track arity parity'.split()+[a+'_'+b for a in ('mine','placebo') for b in ['p','mu','mv','m','f']]
 data={k:np.array(v,dtype=(np.int64 if k=='id' else np.int16 if k in ('w','fund','inc','own','base','j','track','arity','parity') else np.float32)) for k,v in zip(names,zip(*records))};out=dest/f'cal_{i}.npz';np.savez_compressed(out,**data);return dict(i=i,roots=len(r),anchors=len(records),sha=sha(out))
if __name__=='__main__':
 wire=sys.argv[1]=='wire';tag='wire' if wire else 'new';src=P22/('wire_practice' if wire else 'practice1');dest=P22/('wire_cal' if wire else 'cal1');dest.mkdir();ids=[i['i'] for i in read(src/'audit.json')['workers']];tick=time.monotonic()
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(job,[(i,src,dest,tag) for i in ids]))
 dump(dest/'done.json',dict(complete=True,wall=time.monotonic()-tick,workers=rr,bank=sha(P22/'bank'/'memory.npz'),source=sha(src/'audit.json'),versions={k:sha(P22/k) for k in ['actor422.py','public422.py','parent422.py','makecal422.py','MODEL.md']}));print([(x['i'],x['anchors']) for x in rr])
