from study399 import *
import multiprocessing as mp,argparse,traceback,hashlib
def child(i,C,r,c):
 try:
  s=Study(i,C,r);c.send((True,i))
  while True:
   op,p=c.recv()
   if op=='panel':v=s.panel(*p)
   elif op=='mark':s.mark(*p);v=None
   elif op=='select':s.choose();v=None
   elif op=='exit':c.send((True,i));return
   else:raise ValueError(op)
   c.send((True,v))
 except BaseException:
  st=traceback.format_exc();(r/f'child_{i}_error.txt').write_text(st,encoding='utf8');c.send((False,st));raise
def main():
 op=argparse.ArgumentParser();op.add_argument('--wire',action='store_true');a=op.parse_args();C=j(BASE/'run1/start.json')['cfg'];C.update(j(P/'contract.json'));r=P/('wire1' if a.wire else 'run1')
 if a.wire:C.update(sources=[3],starts=C['wire_starts'],seconds=30,max_waves=4,pairs=3,pool=48,trial_pool=42,blind_pool=45,trial_panels=1,blind_panels=1,warm=12,updates=6,period=2,ordinary=2)
 r.mkdir();put(r/'start.json',dict(cfg=C,sha={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['contract.json','MODEL.md','prepare399.py','model399.py','study399.py','run399.py']},warm=j(P/'warm/records.json')));ctx=mp.get_context('spawn');ps=[];cs=[];cost={q:Counter() for q in ['practice','trial','blind']};ok=False;t0=time.monotonic();elapsed=0.;waves=0;marks={}
 def receive():
  out=[]
  for c in cs:
   good,v=c.recv()
   if not good:raise RuntimeError(v)
   out.append(v)
  return out
 def call(op,v):
  for c in cs:c.send((op,v))
  return receive()
 def panel(stage,j):
  out=call('panel',(stage,j))
  for rr in out:cost[stage].update(rr['cost'])
  return sum(o['mechanism'][k]['n'] for o in out for k in K)
 try:
  for i in C['sources']:
   p,c=ctx.Pipe();x=ctx.Process(target=child,args=(i,C,r,c));x.start();c.close();cs.append(p);ps.append(x)
  assert receive()==C['sources'];t=time.monotonic()
  with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as f:
   for jj in range(C['max_waves']):
    nt=panel('practice',jj);waves=jj+1;elapsed=time.monotonic()-t;V.write(f,dict(waves=waves,seconds=elapsed,tickets=nt,episodes=cost['practice']['episodes'],steps=cost['practice']['steps']))
    for sec in (600,1200):
     if sec not in marks and elapsed>=sec:call('mark',('minute_'+str(sec//60),waves));marks[sec]=[waves,elapsed]
    if elapsed>=C['seconds']:break
  put(r/'practice_end.json',dict(waves=waves,seconds=elapsed,marks=marks));call('mark',('last',waves))
  for p in range(C['trial_panels']):panel('trial',p)
  call('select',None)
  for p in range(C['blind_panels']):panel('blind',p)
  call('exit',None)
  for x in ps:x.join()
  ok=all(x.exitcode==0 for x in ps)
 finally:
  if not ok:
   for x in ps:
    if x.is_alive():x.terminate()
  for x in ps:x.join()
  for c in cs:c.close()
  put(r/'exit.json',dict(complete=ok,waves=waves,seconds=elapsed,wall_seconds=time.monotonic()-t0,cost=cost))
 if not ok:raise RuntimeError('incomplete')
if __name__=='__main__':main()

