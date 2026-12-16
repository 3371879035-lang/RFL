from experiment397c import *
import time,multiprocessing as mp,traceback,argparse
def child(i,C,r,conn):
 try:
  st=Study(i,C,r);conn.send((1,i))
  while True:
   nm,j=conn.recv()
   if nm=='practice':data=st.panel(nm,j)
   elif nm=='mark':st.snap('minute_'+str(j[0]),j[1]);data=0
   else:
    st.snap('last',j);tasks=[st.panel('trial',0)];put(st.d/'frozen_before_blind.json',{k+'/'+role:id0 for (k,role),id0 in st.selected.items()})
    st.durable()
    for h in range(C['blind_panels']):tasks.append(st.panel('blind',h))
    conn.send((1,tasks));return
   conn.send((1,data))
 except BaseException:
  msg=traceback.format_exc();(r/('error_'+str(i)+'.txt')).write_text(msg,encoding='utf8');conn.send((0,msg));raise
 finally:conn.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');args=ap.parse_args();C=js(PRE/'run1/start.json')['cfg'];C.update(js(ROOT/'contract.json'));r=ROOT/('wire3' if args.wire else 'run1');r.mkdir()
 if args.wire:C.update(sources=[3],cycle=4,warm_waves=1,max_waves=7,seconds=600,epochs=8,gate_epochs=8,batch=32,pairs=3,pool=42,challenge=34,hold=35,blind_panels=1,starts={'practice':4511000000,'trial':4541000000,'blind':4571000000},phases={'practice':280,'trial':380,'blind':380},seed=39735011)
 put(r/'start.json',dict(cfg=C,code={n:filehash(ROOT/n) for n in ('contract.json','MODEL.md','run397c.py','scope397b.py','experiment397c.py')},past='V396 A(gen8 before wave15), B practice default and measured quartets; no old hold outcome as training'))
 ctx=mp.get_context('spawn');procs=[];cs=[];t0=time.monotonic();n=0;el=0.;marks={};ct=defaultdict(Counter);ok=False
 def send(nm,j):
  for c in cs:c.send((nm,j))
 def recv():
  l=[]
  for c in cs:
   ok,v=c.recv()
   if not ok:raise RuntimeError(v)
   l.append(v)
  return l
 try:
  for i in C['sources']:
   p,q=ctx.Pipe();pr=ctx.Process(target=child,args=(i,C,r,q));pr.start();q.close();procs.append(pr);cs.append(p)
  assert recv()==C['sources'];t=time.monotonic()
  with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as log:
   while n<C['max_waves']:
    send('practice',n)
    for st,c in recv():ct[st].update(c)
    n+=1;el=time.monotonic()-t;write(log,dict(waves=n,seconds=el,episodes=sum(c['episodes'] for c in ct.values()),steps=sum(c['steps'] for c in ct.values())))
    for at in (600,1200):
     if el>=at and at not in marks:send('mark',(at//60,n));recv();marks[at]=[n,el]
    if el>=C['seconds']:break
  put(r/'practice_end.json',dict(waves=n,seconds=el,marks=marks));send('finish',n)
  for res in recv():
   for st,c in res:ct[st].update(c)
  for p in procs:p.join()
  ok=all(p.exitcode==0 for p in procs)
 finally:
  if not ok:
   for p in procs:
    if p.is_alive():p.terminate()
  for p in procs:p.join()
  for c in cs:c.close()
  put(r/'exit.json',dict(complete=ok,waves=n,practice_seconds=el,wall_seconds=time.monotonic()-t0,cost=ct))
 if not ok:raise RuntimeError('incomplete')
if __name__=='__main__':main()
