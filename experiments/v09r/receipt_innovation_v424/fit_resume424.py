"""Resume from both completed receipt nets. The first launcher used o[w['file']] instead of o / w['file']; no value-head training had started."""
from train424 import *
import shutil
if __name__=='__main__':
 o=P24/'fit2';o.mkdir();d=load_data();prev=P24/'fit1';st=read(prev/'start.json');assert st['data']==sha(P24/'data1'/'done.json') and all(st['source'][n]==sha(P24/n) for n in st['source']);tm=time.monotonic();ids=d['id'];I=np.arange(len(ids));tr=I[d['w']%5!=4];va=I[(d['w']%5==4)&(d['fund']>0)];assert not set(ids[tr])&set(ids[va]);rg=np.random.default_rng(424173);uid,rev=np.unique(ids,return_inverse=True);fold=rg.integers(0,2,len(uid))[rev]
 filled=np.empty_like(d['mass0']);ens=np.zeros_like(filled);pw=[];P=T(d['mass0'])
 for k in (0,1):
  f=f'p{k}.npz';a=prev/f;shutil.copyfile(a,o/f);assert sha(a)==sha(o/f);v=dict(np.load(a));b=tr[fold[tr]==k];X,m,s=prep(d,tr[fold[tr]!=k]);np.testing.assert_array_equal(m,v['mx']);np.testing.assert_array_equal(s,v['sx']);net=nnhead(X.shape[1],32)
  with torch.no_grad():
   for j,layer in enumerate([net[0],net[2]]):
    layer.weight.copy_(T(v[f'W{j}'].T));layer.bias.copy_(T(v[f'b{j}']))
   part=torch.cat([ps(net,X,P,ix) for ix in np.array_split(I,32)]).numpy()
  ens+=part/2;filled[b]=part[b];pw.append(dict(file=f,sha=sha(a),nparam=sum(p.numel() for p in net.parameters())))
 va0=d['w']%5==4;filled[va0]=ens[va0];k=va[0];assert np.max(np.abs(propensity(d['x'][k],d['mass0'][k],[dict(np.load(o/w['file'])) for w in pw])-filled[k]))<1e-6
 ll=lambda p:float(-(d['F'][va]*np.log(np.maximum(p[va],1e-26))).sum((2,3)).mean());pd={'held_receipt_logloss':ll(ens),'historical_logloss':ll(d['mass0'])}
 dump(o/'start.json',dict(previous=sha(prev/'start.json'),resume=sha(P24/'fit_resume424.py'),failure=sha(P24/'fit.log'),restored=pw))
 heads={n:gfit(d,o,tr,va,filled,n) for n in ('full','typed','sign')};dump(o/'exit.json',dict(complete=True,p=pw,heads=heads,probability=pd,wall=time.monotonic()-tm,training_unique=len(set(ids[tr])),validation_unique=len(set(ids[va])),start=sha(o/'start.json')));print(pd)
