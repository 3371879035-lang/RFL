from questions446 import *
def inputs_repeat(p,I,v,initial,prior,out):
 a=p['ctrl'][str(I)] if str(I) in p['ctrl'] else p['ctrl'][I];b=p['ctrl'][str(v)] if str(v) in p['ctrl'] else p['ctrl'][v]
 A=[k[2] for k in a['tr']];C=[k[2] for k in b['tr']];l=min(len(A),len(C));first=next((j for j in range(l) if A[j]!=C[j]),l)
 return np.array([float(A!=C),float(a['sub']!=b['sub']),first/max(1,max(len(A),len(C))),float(initial==v),float(prior[v]-prior[I]),out[1]/128.,abs(len(A)-len(C))/16.])
def score(model,x):return float(model['b']+((x-model['m'])/model['s'])@model['coef'])
def fitsh(i):
 o=BASE/'practice_valid';m=rd(o/f'exit_{i}.json');dp=o/f'data_{i}.npz';rp=o/f'raw_{i}.jsonl.gz';assert dig(dp)==m['data'] and dig(rp)==m['raw']
 with np.load(dp) as f:d={k:f[k] for k in ('rt','first','route','prior','y')}
 n=-1;rows=[]
 with gzip.open(rp,'rb') as fp:
  for s in fp:
   if s.startswith(b'["case"'):n+=1;tr={}
   elif s.startswith(b'["branch"'):_,b=json.loads(s);look={}
   elif s.startswith(b'["trial",[24,'):
    _,(_,q,z,c,p)=json.loads(s);look[q]=(z,p)
   elif s.startswith((b'["keep",["practice_0",',b'["keep",["practice_2",')):
    _,(nm,z,c,out)=json.loads(s);I=int(d['first'][n,b,0]);F,_,v,_=out
    if I==v or VAL[z]!=0:continue
    z0,p=look[fullq(I,v)];assert z==z0;assert np.array_equal(out,d['route'][n,b,int(nm[-1])]);x=inputs_repeat(p,I,v,F,d['prior'][n,b],out);tr[b,nm]=[I,v,F,x,[]]
   elif s.startswith(b'["future",'):
    # First 8 of the known physical tapes supply the actual cost and observation. The other 24 are only the target.
    if not any(s.startswith(h) for h in PREFIX):continue
    _,(b,t,p)=json.loads(s)
    for (bb,nm),(I,v,F,x,yy) in tr.items():
     if b!=bb:continue
     c=p['ref']['steps']+sum(len(p['ctrl'][str(k)]['tr']) for k in (I,v));assert 0<c<128;lab=d['y'][n,b,8:].mean(0);delta=int(d['y'][n,b,t-110,v])-int(d['y'][n,b,t-110,I]);new=v if delta>0 else I if delta<0 else F
     yy.append(1000*(lab[new]-lab[F])*(1-c/128.)/c)
   elif s.startswith(b'["end"'):
    for (b,nm),(I,v,F,x,y) in tr.items():
     assert len(y)==8;rows.append([int(d['rt'][n]),x,np.mean(y)])
 return rows
PREFIX=tuple(f'["future",[{b},{t},'.encode() for b in (0,1) for t in range(110,118))
def main():
 o=BASE/'repeat_fit';o.mkdir();wr(o/'start.json',dict(utc=time.time(),protocol=dig(BASE/'REPEAT.md'),source=dig(BASE/'repeat_fit446.py'),input=dig(BASE/'practice_valid'/'done.json')))
 with ProcessPoolExecutor(8) as pp:rows=sum(pp.map(fitsh,range(8)),[])
 rt=np.array([v[0] for v in rows]);x=np.stack([v[1] for v in rows]);y=np.array([v[2] for v in rows]);u,iv,nn=np.unique(rt,return_inverse=True,return_counts=True);tr=np.array([hh('rpt446:'+str(k))%4!=0 for k in rt]);w=1/nn[iv];p=w[tr]/sum(w[tr]);m=p@x[tr];s=np.sqrt(p@(x[tr]-m)**2);s[s<1.e-7]=1.;D=(x[tr]-m)/s;b=p@y[tr];coef=np.linalg.solve(D.T@(p[:,None]*D)+.2*np.eye(D.shape[1]),D.T@(p*(y[tr]-b)));h=b+((x[~tr]-m)/s)@coef;order=np.argsort(h);cw=np.cumsum(w[~tr][order]);threshold=max(0.,h[order][np.searchsorted(cw,cw[-1]/2)]);frac=float(np.average(h>threshold,weights=w[~tr]));model=dict(m=m,s=s,b=b,coef=coef,threshold=threshold,fraction=frac);wr(o/'lock.json',dict(utc=time.time(),rows=len(y),train_roots=len(set(rt[tr])),budget_roots=len(set(rt[~tr])),nonzero=int(np.count_nonzero(y)),model=model));print(enc([len(rows),len(u),threshold,frac]))
if __name__=='__main__':main()

