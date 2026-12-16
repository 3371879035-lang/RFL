from source422 import *
from parent422 import parents,issue,receive_one,D
from actor422 import Bank,apply,features
from public422 import process
def fitted(wire):
 o=P22/('wire_fit' if wire else 'fit1');e=read(o/'exit.json');assert e['complete'];out={}
 for k,m in e['models'].items():
  f=o/m['best']['file'];assert sha(f)==m['best']['sha'];out[k]=dict(np.load(f))
 return out
def public_batch(cs,gr,M,C,R,ww,bank):
 keys=gr['0']+gr['1']
 if not keys:return {}
 dc=[cs[u] for u in keys];arr=lambda n:np.array([p[n] for p in dc]);pp=parents(M,C,R,ww,bank,*[arr(n) for n in ('root','px','stats','inc','s','o')]);return dict(zip(keys,pp))
def lottery(keys,gr,i,k,w):
 return dict(zip(keys,np.concatenate([np.random.default_rng(42231381+i*190031+(k=='T')*71471+w*119701+h*23417).integers(2,size=len(gr[str(h)])) for h in (0,1)]).tolist()))
def pay(t,cs,card,bank):
 s=card['first'];tar=cs['tar'];X=[process(t,tar[j]) for j in (s,1-s)];V=[int(D[token(t,tar[j])]) for j in (s,1-s)];flags={m:[int(apply(features(x,bank.features,bank.cuts),card[m])) for x in X] for m in ('mine','placebo')}
 acts={k:receive_one(a,V[a[0]],X[a[0]],card,bank) for k,a in card['arms'].items()};return V,flags,acts
def worker(args):
 i,out,wire=args;st=world22(i,out,wire);N=base_net();M=oldactor(False);C=learned(False);R=loader(False);ww=weights421(False);B=Bank(P22/'bank'/'memory.npz');model=fitted(wire);ct=Counter();ph=Counter();tick=time.monotonic()
 for w in range(1 if wire else 24):
  pan=panels19(st,w,'blind')
  for k in 'UT':
   fo=out/'capture'/str(i)/f'window_{w}_{k}';fo.mkdir()
   with gzip.open(fo/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,boards,n,gr=common19(st,pan,k,i,w,wire,'blind',f,N,M);ct.update(n);parents_=public_batch(cs,gr,M,C,R,ww,B);coin=lottery(parents_,gr,i,k,w);tickets={u:[p['J'],p['h'].tolist(),p['l'].tolist(),p['own']] for u,p in parents_.items()};obs_marker(f,'ticket422',tickets);pp={}
    for u,p in parents_.items():
     c=cs[u];j=c['job'];tr=c['tar'][p['J']];j.E.stage='incident422';z=actual(j,4,[tr]);rows[u]['incident422']=z;tok=token(z,tr);obs_marker(f,'incident422',u,p['J'],tok);pp[u]=issue(B,p,tok,process(z,tr),model,coin[u]);assert pp[u]['eq']<5e-6
    obs_marker(f,'hyp422',pp);locks={}
    for u,card in pp.items():
     c=cs[u];j=c['job'];j.E.stage='verify422';r=rows[u];r['verify422']=[];locks[u]=[]
     for t in range(5,9):
      z=actual(j,t,c['tar']);y,bs,ac=pay(z,c,card,B);r['verify422'].append(z);locks[u].append(ac);obs_marker(f,'test422',u,t,y,bs,ac)
    obs_marker(f,'seal422',locks)
    for u in pp:
     c=cs[u];j=c['job'];j.E.stage='held422';rows[u]['future422']=[compact(actual(j,t,c['tar'])) for t in range(24,56)]
    obs_marker(f,'end422',len(pp));dump(fo/'records.json',dict(rows=rows,funded=gr,tickets=tickets,cards=pp,actions=locks));ct.update(incident_wholes=len(pp),validation_wholes=8*len(pp),future_wholes=64*len(pp));[ph.update(e.ct) for e in boards]
 return dict(i=i,counts=ct,physical=ph,seconds=time.monotonic()-tick)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';o=P22/('wire_exam' if wire else 'exam1');ids=[0] if wire else list(range(8));fit=P22/('wire_fit' if wire else 'fit1')
 if not wire:assert read(P22/'wire_exam'/'audit.json')['complete']
 begin(o);tick=time.monotonic();dump(o/'start.json',dict(wire=wire,ids=ids,fit=sha(fit/'exit.json'),memory=sha(P22/'bank'/'memory.npz'),versions={f:sha(P22/f) for f in ['PROTOCOL.md','MODEL.md','actor422.py','parent422.py','public422.py','exam422.py','audit422.py','source422.py']}))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,o,wire) for i in ids]))
 dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-tick,workers=rr));print([(r['i'],r['counts']) for r in rr])
