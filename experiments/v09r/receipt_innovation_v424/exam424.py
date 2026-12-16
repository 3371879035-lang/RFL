from card424 import *
def setup(i,o,wire):
 c=read(ev.S4/'run1'/'start.json')['cfg'];d=5000000000*int(wire);c['starts'].update(practice=721142400000+d,blind=722142400000+d);c['seed']=42485337 if not wire else 42426617
 S,lib,ip,e,l=ev.sameC((c,o/'capture'),i,None);md,_=front(i)
 return c,S,lib,ip,e,l,md,{k:ev.Learner(ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:ev.oldmodel(i,k) for k in 'UT'}
def worker(arg):
 i,o,wire=arg;st=setup(i,o,wire);N=base_net();M=oldactor(False);C=learned(False);R=loader(False);ws=weights421(False);eq=loadall();B=eq[0];ct=Counter();ph=Counter()
 for w in range(1 if wire else 12):
  pan=panels19(st,w,'blind')
  for k in 'UT':
   fo=o/'capture'/str(i)/f'window_{w}_{k}';fo.mkdir()
   with gzip.open(fo/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as g:
    rows,cs,boards,count,gr=common19(st,pan,k,i,w,wire,'blind',g,N,M);ct.update(count);pp=public_batch(cs,gr,M,C,R,ws,B);cards={};acts={};obs_marker(g,'first424',{u:p['J'] for u,p in pp.items()})
    for u,p in pp.items():
     c=cs[u];a=c['tar'][p['J']];j=c['job'];j.E.stage='incident424';t=actual(j,4,[a]);rows[u]['incident424']=t;tok=token(t,a);obs_marker(g,'observed4',u,tok);cards[u]=card(eq,p,tok,process(t,a),c['inc'])
    obs_marker(g,'pred424',cards)
    for u,fc in cards.items():
     c=cs[u];j=c['job'];a=c['tar'][fc['first'] if not fc['q'] else 1-fc['first']];j.E.stage='verify424';t=actual(j,5,[a]);rows[u]['verify424']=t;obs=receipt(fc,t,a,B);acts[u]=read_receipt(fc,obs);obs_marker(g,'observed5',u,obs,acts[u])
    obs_marker(g,'kept424',acts)
    for u in cards:
     c=cs[u];j=c['job'];j.E.stage='held424';rows[u]['future424']=[compact(actual(j,t,c['tar'])) for t in range(24,56)]
    obs_marker(g,'end424',len(cards));dump(fo/'records.json',dict(rows=rows,funded=gr));ct.update(incident=len(pp),verification=len(pp),held_alternatives=64*len(pp));[ph.update(E.ct) for E in boards]
 return dict(i=i,counts=dict(ct),physical=dict(ph))
if __name__=='__main__':
 wire=sys.argv[1]=='wire';o=P24/('wire' if wire else 'exam1');ids=[2] if wire else list(range(8))
 if not wire:assert read(P24/'wire'/'audit.json')['complete']
 begin(o);tm=time.monotonic();dump(o/'start.json',dict(ids=ids,wire=wire,fit=sha(P24/'fit2'/'exit.json'),refit=sha(P23/'matched_fit'/'exit.json'),original=sha(P22/'fit1'/'exit.json'),rank=sha(P23/'fit1'/'exit.json'),versions={n:sha(P24/n) for n in ('MODEL.md','PROTOCOL.md','source424.py','actor424.py','card424.py','exam424.py','audit424.py')}))
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(worker,[(i,o,wire) for i in ids]))
 dump(o/'exit.json',dict(complete=True,wall=time.monotonic()-tm,workers=rr));print([(r['i'],r['counts']) for r in rr],flush=True)
