"""Same tested whole candidate, different learned readings of what the test actually did. No interaction with simulator."""
from pathlib import Path
import numpy as np,json,gzip
from collections import Counter,defaultdict
from policy400 import prep
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def put(p,z):
 with p.open('x',encoding='utf8') as f:json.dump(z,f,separators=(',',':'),ensure_ascii=False,allow_nan=False,default=lambda v:v.tolist())
def u(r,y,g):return -1 if r&~y else int(bool(y&~r&g))
def category(a,b):
 tr,x=a;ts,y=b;prefix=lambda seq,i:[row[i] for row in seq]
 ask=any(p!=q for p,q in zip(x,y));act=any(p!=q for p,q in zip(prefix(tr,2),prefix(ts,2)));states=[v[:2] for v in tr]!=[v[:2] for v in ts]
 return 3 if states else 2 if act else 1 if ask else 0
def score():
 r=P/'family1';d=P/'receipt1';n=j(d/'locked.json')['n'];C=j(r/'start.json')['cfg'];M=defaultdict(Counter);examples={};per=defaultdict(lambda:defaultdict(Counter))
 for i in C['sources']:
  RR=j(d/(str(i)+'_before_join.json'))
  with gzip.open(r/'readout2'/(str(i)+'_families.jsonl.gz'),'rt',encoding='utf8') as f:gg={(v['k'],v['panel'],v['h']):v for row in f if (v:=json.loads(row))['ph']=='blind'}
  assert len(gg)==len(RR)
  for v in RR:
   k=v['k'];case=gg[k,v['panel'],v['h']];nom=v['nom'];assert v['root']==case['root'] and case['ids'][nom]==v['rule'] and case['decisions']['fixed_force_nom']==nom;Y=np.asarray(case['ground'])[:,nom];y=float(Y.mean());c=case['decisions']['fixed'];assert c==v['baseline'] and c in [nom,-1];z={n:Y*int(keep) for n,keep in v['retain'].items()};z.update(native=Y*0,proposed=Y,fixed=Y*int(c>=0))
   def inc(key,**val):M[k+'/'+key].update(val);per[i][k+'/'+key].update(val)
   for name,yh in v['pred'].items():inc('cal/'+name,n=1,sq=(y-yh)**2,bias=yh-y,pred=yh,truth=y)
   for name,zv in z.items():inc('arm/'+name,n=1,tapes=len(Y),utility=int(sum(zv)),help=int((zv>0).sum()),harm=int((zv<0).sum()),retained=int(v['retain'].get(name,name=='proposed' or (name=='fixed' and c>=0))))
   for name,other in [('rc','hf'),('rc','hi'),('hf','hi'),('rc','fixed')]:
    delta=z[name]-z[other];inc('paired/'+name+':'+other,n=1,changed=int(v['retain'][name]!=(v['retain'][other] if other in v['retain'] else (c>=0))),utility=int(sum(delta)),positive_families=int(sum(delta)>0),negative_families=int(sum(delta)<0),help=int((delta>0).sum()),harm=int((delta<0).sum()))
    key=k+'/'+name+':'+other+('/help' if y*(v['retain'][name]-(int(v['retain'].get(other,c>=0))))>0 else '/harm')
    if name=='rc' and other=='hf' and sum(delta)!=0 and key not in examples:examples[key]={**v,'future':Y}
   for t,(dy,cl) in enumerate(zip(v['tests'],v['cls'])):
    inc('tested/'+str(cl),trials=1,zero=int(dy==0),help=int(dy>0),harm=int(dy<0))
    if t==2:inc('confirmation/'+str(cl),n=1,observed=dy,zero=int(dy==0),future=y,positive_families=int(y>0),harmful_families=int(y<0),nonzero_after_zero=int(dy==0 and y!=0))
  assert len(RR)==len(gg)
 assert sum(v['n'] for k,v in M.items() if k.endswith('/arm/rc'))==n;put(d/'result.json',dict(metrics=dict(M),by_source={i:dict(v) for i,v in per.items()},examples=examples));print('joined',n)

if __name__=='__main__':score()
