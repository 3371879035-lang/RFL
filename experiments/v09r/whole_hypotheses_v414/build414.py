"""Assemble only old and new *practice* facts into per-source portable numeric tensors."""
from common414 import *
from infra410 import traces
def build(i,kind,origin,out):
 C=[];xx=[];qo=[];ys=[];rs=[];ids=[];ns=[];ct=Counter()
 for dp in sorted((origin/'capture'/str(i)).glob('*_practice')):
  tr=traces(dp)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    if 'q' not in r:continue
    q=r['q'];opts=r['opts']
    if kind=='new':p0=programs(opts);menu=r['menu'];ps=[p0[j] for j in menu];te=r['teaching']
    else:menu=list(range(6));ps=[(j,) for j in menu];te=[r['third'],r['extra'],*r['future']]
    cx,X=encode(tr[k,r['h']],r['g'],opts,ps);n=len(menu);qo.append([q,symbol(r['first_test']['y'][str(q)])]);rr=np.zeros((2,10),np.uint8);Y=np.zeros((10,16),np.uint8)
    for j,j0 in enumerate(menu):
     ss=[symbol(t['y'][str(j0)]) for t in te];assert len(ss)==6
     rr[:,j]=ss[:2];np.add.at(Y[j],ss[2:],1)
    C.append(cx);xx.append(np.pad(X,((0,10-n),(0,0))));ns.append(n);ys.append(Y);rs.append(rr);ids.append(r['rt']);ct['roots']+=1;ct['programs']+=n
 np.savez_compressed(out/f'{kind}_{i}.npz',ctx=np.asarray(C,'float32'),X=np.asarray(xx,'float32'),Q=np.asarray(qo,'int16'),N=np.asarray(ns,'int16'),S=np.asarray(rs,'uint8'),Y=np.asarray(ys,'uint8'),ids=np.asarray(ids,'int64'));return i,ct
def job(a):return build(*a)
if __name__=='__main__':
 kind=sys.argv[1];out=H/('data_'+kind);out.mkdir()
 origins=[H.parent/'challenger_practice_v411'/'practice1',H.parent/'pending_recheck_v412'/'practice1'] if kind=='old' else [H/'teach1']
 if kind=='new':assert read(origins[0]/'audit.json')['complete']
 for z,d in enumerate(origins):
  assert read(d/'exit.json')['complete'];tag=kind+str(z)
  with ProcessPoolExecutor(8) as ex:x=list(ex.map(job,[(i,tag if kind=='old' else 'new',d,out) for i in range(8)]))
  print(tag,x,flush=True)
 dump(out/'exit.json',dict(complete=True,source_hashes=[sha(d/'exit.json') for d in origins],shards={p.name:sha(p) for p in out.glob('*.npz')}))

