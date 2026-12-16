from paths import *
from collections import defaultdict
def one(i):
 md=models(i);groups=defaultdict(list);hist=Counter()
 for dp in sorted((D/'blind1'/'capture'/str(i)).glob('*_blind')):
  tr=traces(dp)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    if 'q' not in r:continue
    dec=decided(md[k],tr[k,r['h']],r['g'],r['opts']);q=dec.q
    F=view(dec,r['opts']);obs=r['obs']['y'][str(q)];o=sym(obs);A=array_y(r['future']);Y=A[:,:,1].mean(0);plans={k:dec.noms[k] for k in ('cross','self')};rr,nn,oc=calcrot(dec,plans,A);u=[]
    for role,tab in plans.items():
     a=int(tab[o]);assert a==r['nom'][role];keep=retained(role,q,a,obs[1],r['one']['y'][str(a)][1],r['two']['y'][str(a)][1]);u.append(Y[a] if keep>=0 else 0.)
    y=u[0]-u[1];yr=rr['cross']-rr['self'];groups['X'].append(F[o]);groups['y'].append(y);groups['z'].append(F[oc[:,q]]);groups['t'].append(yr)
    hist.update(roots=1,live_disagreement=int(r['nom']['cross']!=r['nom']['self']),live_consequence_diff=int(y!=0),rotated_first=8,rot_disagreement=int(np.sum(nn['cross']!=nn['self'])),rot_consequence_diff=int(np.sum(abs(yr)>1e-12)))
 X=np.stack(groups['X']);y=np.array(groups['y']);Z=np.concatenate(groups['z']);t=np.concatenate(groups['t'])
 return dict(i=i,hist=hist,A=X.T@X,b=X.T@y,Ar=Z.T@Z/8,br=Z.T@t/8,sum=float(y.sum()),rs=float(t.sum()/8))
def main():
 out=B/'router1';out.mkdir();start=time.monotonic();origin=D/'blind1'/'audited.json';assert origin.exists();dump(out/'before.json',dict(archive=str(origin),data_sha=sha(origin),look='V410 completed; independent V410b test has not run',sha={p:sha(B/p) for p in ('PROTOCOL.md','router410b.py','teach.py','paths.py')}))
 with ProcessPoolExecutor(8) as pool:rows=list(pool.map(one,range(8)))
 N=sum(r['hist']['roots'] for r in rows);combine=lambda k:sum(r[k] for r in rows);A,b,C,d=(combine(k) for k in ('A','b','Ar','br'));eye=np.eye(len(b))*2
 mean=(combine('sum')+combine('rs'))/(2*N);w={'mixed':np.linalg.solve(eye+(A+C)/2,(b+d)/2),'live':np.linalg.solve(eye+A,b),'rotated':np.linalg.solve(eye+C,d)}
 with (out/'route.npz').open('xb') as f:np.savez_compressed(f,**w,mean=mean)
 dump(out/'training.json',dict(sources=[dict(i=r['i'],n=r['hist']) for r in rows],N=N,mean=mean,features=len(b),pooled_roots=N,weights_sha=sha(out/'route.npz'),wall=time.monotonic()-start));print('trained',N,'constant mean',mean,flush=True)
if __name__=='__main__':main()

