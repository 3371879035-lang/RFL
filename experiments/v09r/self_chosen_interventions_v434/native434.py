from pathlib import Path
import sys
DIR=Path(__file__).resolve().parent;sys.setrecursionlimit(4000);sys.path.insert(0,str(DIR.parent/'intervention_questions_v433'))
import native433 as src
import public434 as pb
from deploy434 import Ensemble,realize
import numpy as np,time,gzip
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
OUT=DIR/'live1';WINS=40;START=982143400000;SEED=43418937
def world(i):
 cfg=src.read(src.ev.S4/'run1'/'start.json')['cfg'];cfg['starts'].update(practice=981143400000,blind=START);cfg['seed']=SEED
 S,lb,ip,e,l=src.ev.sameC((cfg,OUT/'capture'),i,None);md,_=src.front(i);return cfg,S,lb,ip,e,l,md,{k:src.ev.Learner(src.ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:src.ev.oldmodel(i,k) for k in 'UT'}
def baseline(j,t):
 return j.E.play(j.r['h'],t,j.ep.menu[j.r['bn']])
def regular(ct,ys):
 cc=np.array(ct,int);cc[:,0]+=len(ys);cc[:,1]+=np.asarray(ys).sum(0);return int(np.argmax(np.r_[0,cc[:,1]/cc[:,0]]))
def session(fd,active,model,weights,i,k,w):
 ds={};scout={};lookup={};receipts={};locks={};boards={id(j.E):j.E for e,j in active};old={bd:bd.ct.copy() for bd in boards.values()};ph=Counter()
 with gzip.open(fd/'intervention.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for bd in boards.values():bd.f=src.Lane(f,bd.pan)
  mark=lambda name,*a:src.obs_marker(f,name,*a)
  mark('weights',weights)
  for e,j in active:
   u=e['u'];j.E.stage='scout434';bs=[baseline(j,t) for t in range(8,13)];rules=[[j.opts[a] for a in j.ps[v]] for v in e['pair']];s=np.array([pb.descriptor(b['tr'],b['sub'],b['bit'],j.r['g'],rules) for b in bs],dtype='f2');coin=src.public_coin(i,w,k,u,43423);uniform=coin%5;other=(uniform+1+src.public_coin(i,w,k,u,43424)%4)%5;scout[u]=bs;ds[u]=dict(scouts=[b['sid'] for b in bs],uniform=uniform,other=other,scout_bits=[int(b['bit']) for b in bs]);ticket,tabs=model.ticket(e['x'],s,uniform);lookup[u]=(ticket,tabs);mark('predict_and_choose_before_interventions',u,ds[u],ticket)
  mark('all_tickets_sealed',len(active));f.flush()
  for e,j in active:
   u=e['u'];ticket,tabs=lookup[u];z=ds[u];opt=ticket['views']['chosen']['d'];un=z['uniform'];other=z['other'];rr={};vals={};j.E.stage='replay434'
   for di in sorted({opt,un,other}):
    b=scout[u][di];raw,res,bb,edit=src.paid(j,8+di,e['pair']);assert raw[0]==b['sid'] and bb==b['bit'];val=np.asarray(res);y=pb.ycode(val[:,1],val[:,2]);m1,m2=[pb.proc(b['tr'],b['sub'],v['tr'],v['sub']) for v in edit];rr[di]=[int(y),4*m1+m2];vals[di]=(val[:,0]).tolist();z.setdefault('trials',{})[str(di)]=raw
   receipts[u]=rr;mark('per_branch_actual_receipts',u,rr)
   c=realize(ticket,tabs,rr[opt],'chosen');r=realize(ticket,tabs,rr[un],'uniform');acts=dict(chosen=c['act'],uniform=r['act'],chosen_terminal=c['term_act'],no_pair=ticket['prior_act'],ordinary_chosen=regular(e['counts'],[vals[opt]]),ordinary_uniform=regular(e['counts'],[vals[un]]),ordinary_two=regular(e['counts'],[vals[un],vals[other]]))
   locks[u]=dict(acts=acts,chosen=c,uniform=r,prior=ticket['prior'],prior_v=ticket['prior_v'])
  mark('lock_all_before_held',locks);f.flush()
  for e,j in active:
   u=e['u'];j.E.stage='future434';ds[u]['held']=[src.paid(j,t,e['pair'])[0] for t in range(24,56)]
  mark('end',len(active))
 src.dump(fd/'decisions.json',dict(sessions=ds,locked=locks))
 for bd in boards.values():ph.update(bd.ct-old[bd]);bd.visible.clear();bd.cache.clear();bd.re.clear();bd.ro.clear()
 return ph
def worker(i):
 now=time.monotonic();st=world(i);md=src.models();queue=[];ct=Counter();pc=Counter();fc=Counter()
 for w in range(WINS):
  panels=src.panels19(st,w,'blind')
  for k in 'UT':
   fd=OUT/'capture'/str(i)/f'window_{w}_{k}';active,c,p=src.before(i,st,md,w,k,panels,fd);ct.update(c);pc.update(p);queue.append((w,k,fd,active))
 src.dump(OUT/f'prefix_{i}.json',dict(counts=ct,prefix=pc,seconds=time.monotonic()-now))
 while not (DIR/'fit'/'done.json').exists():time.sleep(3)
 fit=pb.read(DIR/'fit'/'done.json');xx=[DIR/'fit'/v['file'] for v in fit['selected']];hh=[pb.sha(f) for f in xx];assert fit['complete'] and hh==[v['sha'] for v in fit['selected']];mod=Ensemble(xx)
 for w,k,fd,active in queue:fc.update(session(fd,active,mod,hh,i,k,w))
 res=dict(i=i,counts=ct,prefix=pc,post=fc,elapsed=time.monotonic()-now,hashes=hh);src.dump(OUT/f'exit_{i}.json',res);return res
if __name__=='__main__':
 src.begin(OUT);tm=time.monotonic();src.dump(OUT/'start.json',dict(start=START,seed=SEED,workers=8,windows=WINS,training=pb.sha(DIR/'fit'/'start.json'),inherited_prefix=pb.sha(DIR.parent/'intervention_questions_v433'/'native433.py'),code={n:pb.sha(DIR/n) for n in ('native434.py','public434.py','deploy434.py','PROTOCOL.md','MATH.md')},fresh_followup=True))
 with ProcessPoolExecutor(8) as pool:rows=list(pool.map(worker,range(8)))
 src.dump(OUT/'exit.json',dict(complete=True,workers=rows,wall=time.monotonic()-tm));print([r['counts'] for r in rows])
