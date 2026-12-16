from pathlib import Path
from plant400 import V,Env,j,put,P
from collections import Counter
from grounded400 import GroundedDecision
from policy400 import Trained
from concurrent.futures import ProcessPoolExecutor
import numpy as np,time,gzip,argparse,hashlib
def source(args):
 i,r,C=args;W=V.World(i,C,r);laws=j(V.LAST/'app1'/str(i)/'library.json');K=['U','T'];ip={k:V.init394(i,k)['augmented'] for k in K};stats=Counter()
 for pp in range(C['n_panels']):
  Z,_,d,up,co=W.panel('blind',pp,C['pool']);cc=Counter({'up/'+n:int(v) for n,v in up.items()});cc.update(co)
  with gzip.open(d/'action.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f,gzip.open(d/'reference.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rf:
   for k in K:
    z=Z[k];b,_=V.public_rule(z,laws[k],ip[k]);E=Env(W,k,z,b,f,rf);E.phase('frozen_whole');folder=P/'run2/portable'/str(i)/k;model=Trained.load(folder,'live').model;ordinary=Trained.load(folder,'ordinary').model;roles=[('native',model),('first_only',model),('open',model),('ordinary',ordinary),('live',model),('skip',GroundedDecision(model,'skip')),('identity',GroundedDecision(model,'identity'))];rng=np.random.default_rng(C['seed']+391*i+67*pp+771*(k=='T'));ids=rng.permutation(np.flatnonzero(z['reach']))[:C['tickets']];put(d/(k+'_inputs.json'),dict(roots=z['ids'],g=z['g'],legal=z['legal'],b=b,receivers=ids));rows=[]
    for hh in ids:
     h=int(hh);res={name:E.play(h,name,pol,name) for name,pol in roles};ref=E.ref(h);y0=E.val(h,res['native']['id']);rows.append(dict(h=h,root=int(z['ids'][h]),ref=ref['id'],arms=res,gain={name:E.val(h,a['id'])-y0 for name,a in res.items()}))
    put(d/(k+'_rows.json'),rows);cc.update(E.count);cc['reference']+=E.nr.n;cc['reference_steps']+=E.nr.steps
  put(d/'cost.json',cc);stats.update(cc)
 put(W.d/'end.json',stats);return i
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;C=j(P/'run2/start.json')['cfg'];C.update(j(P/'identity_contract.json'));r=P/('identity_wire1' if w else 'identity1');r.mkdir()
 if w:C.update(sources=[4],workers=1,starts=C['wire_starts'],pool=36,tickets=3,n_panels=1)
 put(r/'start.json',dict(cfg=C,model='V400 A run2 portable/last and ordinary',sha={s:hashlib.sha256((P/s).read_bytes()).hexdigest() for s in ['identity_contract.json','grounded400.py','identity400.py','policy400.py']}));t=time.monotonic();ok=False
 try:
  with ProcessPoolExecutor(max_workers=C['workers']) as pool:
   for i in pool.map(source,[(i,r,C) for i in C['sources']]):print('finished',i,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-t))
if __name__=='__main__':main()

