from study398 import *
import argparse,multiprocessing as mp,traceback
def child(i,C,d,c):
 try:
  s=Study(i,C,d);c.send((True,i))
  while True:
   op,p=c.recv()
   if op=='learn':result=s.panel('practice',p)
   elif op=='mark':s.mark('minute_'+str(p[0]),p[1]);result=None
   elif op=='end':
    s.mark('last',p);result=[s.panel('trial',0)];put(s.d/'choice_before_blind.json',s.selected);s.durable()
    for j0 in range(C['blind_panels']):result.append(s.panel('blind',j0))
    c.send((True,result));return
   else:raise ValueError(op)
   c.send((True,result))
 except BaseException:
  err=traceback.format_exc();(d/('failure_'+str(i)+'.txt')).write_text(err,encoding='utf8');c.send((False,err));raise
 finally:c.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;C=V.js(OLD/'run1/start.json')['cfg'];C.update(j(HERE/'contract.json'));r=HERE/('wire1' if w else 'run1')
 if w:C.update(sources=[3],cycle=4,pool=66,tickets=2,challenge=32,hold=35,blind_panels=1,warm_steps=10,train_steps=8,max_waves=6,seconds=180,starts=C['wire_starts'],phases={'practice':380,'trial':400,'blind':420},seed=39852277)
 r.mkdir();put(r/'start.json',dict(cfg=C,pinned={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['run398.py','study398.py','learner398.py','contract.json','MODEL.md']},parent='V397 ordinary practice and prior, not prior blind outcomes as training targets'));ctx=mp.get_context('spawn');ps=[];cs=[];n=0;elapsed=0;marks={};ct=defaultdict(Counter);ok=False;t0=time.monotonic()
 def pair(op,v):
  for c in cs:c.send((op,v))
  return recv()
 def recv():
  ans=[]
  for c in cs:
   ok,v=c.recv()
   if not ok:raise RuntimeError(v)
   ans.append(v)
  return ans
 try:
  for i in C['sources']:
   c,cc=ctx.Pipe();p=ctx.Process(target=child,args=(i,C,r,cc));p.start();cc.close();ps.append(p);cs.append(c)
  assert recv()==C['sources'];start=time.monotonic()
  with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as log:
   while n<C['max_waves']:
    for stage,co in pair('learn',n):ct[stage].update(co)
    n+=1;elapsed=time.monotonic()-start;V.write(log,dict(waves=n,seconds=elapsed,episodes=sum(t['episodes'] for t in ct.values()),steps=sum(t['steps'] for t in ct.values())))
    for m in (600,1200):
     if elapsed>=m and m not in marks:pair('mark',(m//60,n));marks[m]=[n,elapsed]
    if elapsed>=C['seconds']:break
  put(r/'practice_end.json',dict(waves=n,seconds=elapsed,marks=marks))
  for v in pair('end',n):
   for stage,co in v:ct[stage].update(co)
  for p in ps:p.join()
  ok=all(p.exitcode==0 for p in ps)
 finally:
  if not ok:
   for p in ps:
    if p.is_alive():p.terminate()
  for p in ps:p.join()
  for c in cs:c.close()
  put(r/'exit.json',dict(complete=ok,waves=n,seconds=elapsed,wall_seconds=time.monotonic()-t0,cost=ct))
 if not ok:raise RuntimeError('incomplete')
if __name__=='__main__':main()
