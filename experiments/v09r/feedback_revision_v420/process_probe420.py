from exam420 import *
from actor420 import inputs,mix,marginal,VAL
def part(args):
 i=args;d=P20/'practice1';M=oldactor(False);V=loader(False);file=d/f'data_{i}.npz';assert sha(file)==read(d/'audit.json')['workers'][i]['sha'];Z=np.load(file);sel=np.flatnonzero((Z['inc']==0)&(Z['fund']>0)&(DU[Z['O']]!=0).any(1));look={};rows=[];studied=0
 for a in range(0,len(sel),192):
  ii=sel[a:a+192];s=Z['first'][ii];j=Z['ask'][ii];ctx=context(M,Z['root'][ii],Z['px'][ii],Z['stats'][ii],Z['inc'][ii]);ds=inputs(ctx,0,s,Z['receipt'][ii],j);p,c=mix(ds,V.ws);m=c@VAL;pri=marginal(p,c)@VAL
  for n,z in enumerate(ii):
   key=(int(Z['window'][z]),int(Z['track'][z]),int(Z['id'][z]));assert key not in look;YY=Z['Y'][z,:,j[n]];look[key]=(ds['X'][n],pri[n],m[n],int(s[n]),int(Z['receipt'][z]),int(j[n]),Z['O'][z],np.array([YY[:12].mean(),YY[12:].mean()]))
 for fo in sorted((d/'capture'/str(i)).glob('window_*')):
  _,w,k=fo.name.split('_');w=int(w);tk=int(k=='T');zz=read(fo/'records.json')
  for uid in zz['funded']['0']:
   r=zz['rows'][uid];rt=r['rt'];key=w,tk,rt
   if key not in look:continue
   X,prior,mu,s,o,j,hist,Y=look[key];studied+=1;prog=targets(r)[j];assert zz['study'][uid]==j
   for t,ts in enumerate(r['O20']):
    tok=int(hist[t]);assert token(ts,prog)==tok
    if DU[tok]==0:continue
    process=np.array(entry(ts,prog,'event')[:8],int);local=int(entry(ts,prog)[0]);g=np.r_[np.eye(4)[local],np.eye(5)[process].ravel()];P=np.r_[g*(DU[tok]<0),g*(DU[tok]>0)];bv=np.r_[X,np.eye(8)[tok],prior,mu[tok]];rows.append((bv,P,mu[tok,0],Y,w,tk,rt,o,tok,s==j,i))
 assert studied==len(look);return {n:np.array(a) for n,a in zip('X P old Y w track root first second repeat i'.split(),zip(*rows))}
def fit(x,y,tr,va):
 m=x[tr].mean(0);sd=np.maximum(.04,x[tr].std(0));A=(x[tr]-m)/sd;B=(x[va]-m)/sd;bias=y[tr].mean();beta=np.linalg.solve(A.T@A+.05*len(A)*np.eye(A.shape[1]),A.T@(y[tr]-bias));return bias+B@beta
def run():
 o=P20/'process_probe_b';o.mkdir();t=time.monotonic()
 with ProcessPoolExecutor(8) as pp:g=list(pp.map(part,range(8)))
 d={k:np.concatenate([a[k] for a in g]) for k in g[0]};X=d['X'];y=d['Y'].mean(1);res=y-d['old'];tr=np.flatnonzero(d['w']%5!=4);va=np.flatnonzero(d['w']%5==4);P=d['P'];perm=P.copy();rnd=np.random.default_rng(42093017)
 for ix in (tr,va):
  groups={}
  for j in ix:groups.setdefault(tuple(d[f][j] for f in ('i','track','second','repeat')),[]).append(j)
  for q in groups.values():perm[q]=P[rnd.permutation(q)]
 predictions={'unchanged':d['old'][va],'base':d['old'][va]+fit(X,res,tr,va),'process':d['old'][va]+fit(np.column_stack((X,P)),res,tr,va),'permuted':d['old'][va]+fit(np.column_stack((X,perm)),res,tr,va)}
 def stat(ix):
  if not len(ix):return dict(n=0)
  roots={(int(d['i'][v]),int(d['track'][v]),int(d['root'][v])) for v in va[ix]};z=y[va[ix]];report={k:dict(mse=float(np.mean((p[ix]-z)**2)),signed_bias=float(np.mean(p[ix]-z))) for k,p in predictions.items()};ps=predictions['process'][ix];bs=predictions['base'][ix];Y=d['Y'][va[ix]];halves=[float(np.mean((bs-Y[:,k])**2-(ps-Y[:,k])**2)) for k in (0,1)];each={str(i):float(np.mean(((bs-z)**2-(ps-z)**2)[d['i'][va[ix]]==i])) for i in set(d['i'][va[ix]])};return dict(n=len(ix),distinct_cases=len(roots),models=report,base_mse_minus_process=report['base']['mse']-report['process']['mse'],future_halves_improvements=halves,per_source_improvement=each)
 R={n:stat(np.flatnonzero(mask)) for n,mask in [('all_nonzero',np.ones(len(va),bool)),('positive',DU[d['second'][va]]>0),('negative',DU[d['second'][va]]<0),('same_negative_then_positive',(DU[d['second'][va]]>0)&(DU[d['first'][va]]<0)&d['repeat'][va])]}
 result=dict(scope='development prediction-only after V420 blind, no policy edit/new interaction',training_events=len(tr),feature_width=X.shape[1],process_feature_width=P.shape[1],n_hold=len(va),fit=sha(P20/'fit1'/'exit.json'),training_root_clusters=len(set(zip(d['i'][tr],d['track'][tr],d['root'][tr]))),held=R,wall=time.monotonic()-t);dump(o/'result.json',result);print('probe',[(n,v['n'],v.get('base_mse_minus_process')) for n,v in R.items()])
if __name__=='__main__':run()

