"""Post-hoc physical completion of the receiver's one-later-request menu. No fitting or adoption."""
from study399 import V,Session
from prepare399 import P,j,write
from sites390r import SiteStream
from arena388i2 import pub
from types import SimpleNamespace
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse,gzip,json,time,hashlib,numpy as np
def u(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
def registers(s,C,panel):
 # Only the world/actuator allocation lines from the historical public-stream frame(); no upstream farming or labels.
 N=C['phases']['blind']//6;root=s.s;B=SiteStream.frame.__globals__['B']
 for side in (0,1):
  bags=[root.arena.allocate(C['starts']['blind']+side*C['side']+v*C['stride']+panel*N,N,reg) for v,reg in enumerate(('A','B','C'))];ids=[r for tri in zip(*bags) for r in tri]
  root.modes.update(zip(ids,B.old.m.old.prev.prev.old.old.prev.slots(s.seed*53+137*(2*list(C['phases']).index('blind')+side)+997*panel,len(ids)),strict=True))
  if side:
   for r in ids:root.arena.specs[r]=B.legacy_tight(root.arena.specs[r])
def source(args):
 i,r,base,C=args;s=SiteStream(i,C,r);W=SimpleNamespace(st=SimpleNamespace(s=s));home=r/str(i);M=defaultdict(Counter);ex={};allrows=[];seq=0
 with gzip.open(home/'additional_paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as log:
  for pan in range(C['blind_waves']):
   registers(s,C,pan);d=base/str(i)/f'{pan:03}_blind';raw={}
   with gzip.open(d/'actual.jsonl.gz','rt',encoding='utf8') as f:
    for ln in f:
     if ln.startswith('["finish",'):
      l=json.loads(ln);raw[l[2],l[3],l[5],l[6],l[7]]=(l[8]['z'],l[9],l[10],l[11],l[1])
   with np.load(d/'public_before.npz') as zp:
    for k in ['U','T']:
     z={v[2:]:zp[v] for v in zp.files if v.startswith(k+'_')};get=lambda a:j(d/(k+'_'+a+'.json'));po=get('pool');hy=get('hypotheses_before_cross');sets=get('settled')['cases'];outs=get('actual_target_actions');calls=get('committed_before_target_outcome')
     for tk,c,an,old in zip(hy['tickets'],calls,sets,outs,strict=True):
      h=tk['t'];bad=tk['bad'];early=po['early'][h];rt=po['roots'][h];assert rt==int(z['ids'][h]);gg=po['g'][h];ref=an['target_ref']['bit'];y0,tr0,in0,ex0,baseid=raw[k,h,bad,-1,-1];assert old['keep']['id']==baseid and len(tr0)<=14;keep=u(ref,y0,gg);tm=c['pred'].get('learned',{}).get('time',-1)
      paid=max([0,an['target_scores']['literal']]+[u(ref,v['z'],gg)-keep for v in an['extra_tested'].values()]);best_tm=0;allmax=0;minimum=0;plus=[];cost=Counter();grid=[]
      for t in range(6,len(tr0)):
       for a in range(4):
        tag=(k,h,bad,t,a)
        if a==tr0[t][1]:
         if tag in raw:assert raw[tag][:4]==(y0,tr0,in0,ex0)
         end,body,req,exe,rid=y0,tr0,in0,ex0,baseid;kind='ordinary';cost['ordinary_reuses']+=1
        elif tag in raw:end,body,req,exe,rid=raw[tag];kind='existing';cost['existing_reuses']+=1
        else:
         E=Session(W,z,h,int(early))
         while E.e.live:
          ix=len(E.sub);o=E.ob();E.send(ix,bad if ix==5 else a if ix==t else o[9],o)
         out=E.e.finish();end=int(out.result);body=pub(out);req=E.sub;exe=E.did;assert exe==[e[2] for e in body] and req[5]==bad and req[t]==a;seq+=1;rid=seq;kind='new';cost['new_paths']+=1;cost['new_steps']+=len(body);V.write(log,[seq,k,pan,h,rt,bad,t,a,end,body,req,exe])
        assert body[:t]==tr0[:t] and body[t][:2]==tr0[t][:2] and req[:t]==in0[:t] and exe[:t]==ex0[:t]
        v=u(ref,end,gg)-keep;allmax=max(allmax,v);minimum=min(minimum,v)
        if t==tm:best_tm=max(best_tm,v)
        if v>0:plus.append([t,a,v,int(exe[t])])
        grid.append([t,a,kind,rid,v])
      assert allmax>=best_tm and allmax>=paid
      nm=M[k];nm.update(cost);nm.update(n=1,old_paid_positive=int(paid>0),nominated_time_positive=int(best_tm>0),any_later_positive=int(allmax>0),newly_exposed=int(paid==0 and allmax>0),other_time_only=int(best_tm==0 and allmax>0),any_later_harm=int(minimum<0),any_later_difference=int(minimum<0 or allmax>0),old_paid_upper=paid,nominated_time_upper=best_tm,any_later_upper=allmax)
      row=dict(k=k,panel=pan,h=h,root=rt,t5=bad,nominated_time=tm,ref=ref,ordinary=y0,old_paid=paid,same_time=best_tm,any_later=allmax,positive=plus,grid=grid);allrows.append(row)
      if k not in ex and allmax>0 and paid==0:ex[k]={a:v for a,v in row.items() if a!='grid'}
 assert seq<=C['blind_waves']*C['tickets']*2*8*3
 write(home/'receivers.json',allrows);write(home/'summary.json',dict(metrics=dict(M),examples=ex));return i,dict(M),ex
def main():
 a=argparse.ArgumentParser();a.add_argument('--wire',action='store_true');w=a.parse_args().wire;base=P/('sequence_wire2' if w else 'sequence2');assert j(base/'exit.json')['complete'];C=j(base/'start.json')['cfg'];r=P/('coverage_wire1' if w else 'coverage1');r.mkdir();write(r/'start.json',dict(parent=str(base),cfg=C,sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()));ok=False;t=time.monotonic();m=defaultdict(Counter);ex={}
 try:
  with ProcessPoolExecutor(max_workers=min(4,len(C['sources']))) as pool:
   for i,rows,ee in pool.map(source,[(i,r,base,C) for i in C['sources']]):
    for k,v in rows.items():m[k].update(v)
    for k,v in ee.items():ex.setdefault(k,dict(source=i,**v))
  ok=True
 finally:write(r/'exit.json',dict(complete=ok,seconds=time.monotonic()-t,metrics=dict(m),examples=ex))
if __name__=='__main__':main()
