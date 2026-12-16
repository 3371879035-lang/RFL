from source423 import *
from policy423 import card,verify
def models23(wire):
 o=P23/('wire_fit' if wire else 'fit1');e=read(o/'exit.json');assert e['complete'];w={}
 for k,z in e['models'].items():
  f=o/z['best']['file'];assert sha(f)==z['best']['sha'];w[k]=dict(np.load(f))
 return w
def equip(wire):
 Y=np.load(P23/'bank'/'halves.npz')['Y'];return Bank(P22/'bank'/'memory.npz'),Y,models23(wire),fitted(False)
def worker(arg):
 i,o,wire=arg;st=world23(i,o,wire);N=base_net();M=oldactor(False);C=learned(False);R=loader(False);ws=weights421(False);B,Y,models,ow=equip(wire);ct=Counter();ph=Counter();tm=time.monotonic()
 for w in range(1 if wire else 32):
  pan=panels19(st,w,'blind')
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';fo.mkdir()
   with gzip.open(fo/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,boards,n,gr=common19(st,pan,k,i,w,wire,'blind',f,N,M);ct.update(n);pp=public_batch(cs,gr,M,C,R,ws,B);coins=lottery(pp,gr,i,k,w);tickets={u:p['J'] for u,p in pp.items()};obs_marker(f,'tickets423',tickets);cards={};acts={}
    for u,p in pp.items():
     c=cs[u];jj=c['job'];g=c['tar'][p['J']];jj.E.stage='incident423';z=actual(jj,4,[g]);rows[u]['incident423']=z;tok=token(z,g);obs_marker(f,'incident423',u,p['J'],tok);cards[u]=card(B,Y,p,tok,process(z,g),c['inc'],models,ow,coins[u])
    obs_marker(f,'predict423',cards)
    for u,a in cards.items():
     c=cs[u];jj=c['job'];jj.E.stage='verify423';r=rows[u];r['verify423']=[];acts[u]=[]
     for ti in range(5,9):
      z=actual(jj,ti,c['tar']);v,b,ac=verify(B,a,c['tar'],z);r['verify423'].append(z);acts[u].append(ac);obs_marker(f,'test423',u,ti,v,b,ac)
    obs_marker(f,'seal423',acts)
    for u in cards:
     c=cs[u];jj=c['job'];jj.E.stage='held423';rows[u]['future423']=[compact(actual(jj,t,c['tar'])) for t in range(24,56)]
    obs_marker(f,'end423',len(cards));dump(fo/'records.json',dict(rows=rows,funded=gr,cards=cards,actions=acts));ct.update(incident_wholes=len(cards),validation_wholes=8*len(cards),future_wholes=64*len(cards));[ph.update(e.ct) for e in boards]
 return dict(i=i,counts=ct,physical=ph,wall=time.monotonic()-tm)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';ids=[0] if wire else list(range(8));o=P23/('wire_exam' if wire else 'exam1');fit=P23/('wire_fit' if wire else 'fit1')
 if not wire:assert read(P23/'wire_exam'/'audit.json')['complete']
 begin(o);tm=time.monotonic();dump(o/'start.json',dict(wire=wire,ids=ids,fit=sha(fit/'exit.json'),bank=sha(P23/'bank'/'halves.npz'),archive=sha(P22/'bank'/'memory.npz'),old=sha(P22/'fit1'/'exit.json'),versions={k:sha(P23/k) for k in ('PROTOCOL.md','MODEL.md','source423.py','actor423.py','policy423.py','exam423.py','audit423.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,o,wire) for i in ids]))
 dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-tm,workers=rr));print([(x['i'],x['counts']) for x in rr])
