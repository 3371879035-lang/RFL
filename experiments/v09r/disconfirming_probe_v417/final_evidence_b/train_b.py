from pathlib import Path
import sys
B=Path(__file__).resolve().parent;sys.path.insert(0,str(B.parent))
from exam417 import weights,ProbeNet,D,read,dump,sha,np,time
from planner417 import query
from reader417b import embed,before,design
def go():
 o=B/'fit1';o.mkdir();st=time.monotonic();src=D/'practice1';meta=read(src/'audit.json');f=weights(False);net=ProbeNet(f);dump(o/'start.json',dict(protocol=sha(B/'PROTOCOL.md'),model=sha(f),src=sha(src/'audit.json'),code={x:sha(B/x) for x in ('reader417b.py','train_b.py')}))
 sums=[None,None];ns=[0,0];cache=[[],[]];ys=[[],[]];nr=[0,0]
 def flush(g):
  if not cache[g]:return
  X=np.concatenate(cache[g],axis=0);y=np.concatenate(ys[g]);cache[g].clear();ys[g].clear();S=X.T@X;v=X.T@y;q=float(y@y)
  if sums[g] is None:sums[g]=[S,v,q]
  else:sums[g][0]+=S;sums[g][1]+=v;sums[g][2]+=q
  ns[g]+=len(X)
 for name,h in meta['shards'].items():
  assert h==sha(src/name)
  with np.load(src/name) as z:items=[z[x] for x in ('root','probes','num','stats','incumbent','obs','confirm','future','waves')]
  for r,p,n,c,inc,obs,conf,Y,w in zip(*items):
   g=int(w%8==7);nr[g]+=1;mu=Y.mean(0);xx=[];yy=[];emb=embed(net,r,p);ask=query(*net.distributions(r,p[:n]),list(range(n)));ps=ask['probe']
   for d in range(3):
    for j in (0,1):
     bb,cc=before(emb,c,int(inc),ps,ask,obs[d,ps],int(obs[d,ps,8])-2,j);codes=[*(conf[:,j].astype(int)+2),5,5,5];v=design(bb,cc,codes);z=np.concatenate((v,(v[:,1]-v[:,0])[:,None,:]),axis=1);xx.append(z.reshape(-1,z.shape[-1]));yy.append(np.tile([mu[0],mu[1],mu[1]-mu[0]],len(codes)))
   cache[g].append(np.vstack(xx));ys[g].append(np.concatenate(yy))
   if len(cache[g])==48:flush(g)
 for g in (0,1):flush(g)
 train,valid=sums;S,v,q=train;dim=len(v);cuts=[.0001,.001,.01,.1];paths=[];scores=[]
 for ridge in cuts:
  reg=np.full(dim,ridge*ns[0]);reg[0]=0.;coef=np.linalg.solve(S+np.diag(reg),v);A,b,c=valid;loss=float((coef@A@coef-2*b@coef+c)/ns[1]);scores.append(loss);paths.append(coef)
 i=int(np.argmin(scores));p=o/'head.npz';np.savez_compressed(p,beta=paths[i]);dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-st,train=nr[0],valid=nr[1],parameters=dim,squared_error_terms=ns,ridge=cuts[i],scores=list(zip(cuts,scores)),sha=sha(p)));print(nr,dim,cuts[i],scores,flush=True)
if __name__=='__main__':go()

