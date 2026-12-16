from study400b import *
import multiprocessing as mp,traceback,argparse,hashlib
def child(i,C,r,c):
 try:
  s=Study(i,C,r);c.send((True,i))
  while True:
   op,p=c.recv()
   if op=='panel':result=s.panel(*p)
   elif op=='mark':s.mark(*p);result=None
   elif op=='freeze':s.freeze();result=None
   elif op=='exit':c.send((True,i));return
   else:raise ValueError(op)
   c.send((True,result))
 except BaseException:
  t=traceback.format_exc();(r/f'SOURCE_{i}_ERROR.txt').write_text(t,encoding='utf8');c.send((False,t));raise
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;C=j(LAST/'run1/start.json')['cfg'];C.update(j(P/'contract_b.json'));r=P/('wire2' if w else 'run2');r.mkdir()
 if w:C.update(starts=C['wire_starts'],sources=[3],workers=1,seconds=C['wire_seconds'],cap=C['wire_cap'],pool=74,eval_pool=52,review_cases=2,scouts=4,eval_cases=3,period=1,updates=4,batch=32,block=2,trial_panels=1,blind_panels=1)
 name=['contract_b.json','MODEL.md','learner400.py','plant400.py','practice400b.py','study400b.py','run400b.py'];put(r/'start.json',dict(cfg=C,sha={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in name}));ctx=mp.get_context('spawn');ps=[];cs=[];cost={s:Counter() for s in ['practice','trial','blind']};t0=time.monotonic();waves=0;elapsed=0.;marks={};ok=False
 def receive():
  out=[]
  for c in cs:
   good,v=c.recv()
   if not good:raise RuntimeError(v)
   out.append(v)
  return out
 def call(op,p):
  for c in cs:c.send((op,p))
  return receive()
 def panel(ph,w):
  vals=call('panel',(ph,w))
  for z in vals:cost[ph].update(z['cost'])
  return sum(z['ntr'] for z in vals)
 try:
  for i in C['sources']:
   p,c=ctx.Pipe();h=ctx.Process(target=child,args=(i,C,r,c));h.start();c.close();ps.append(h);cs.append(p)
  assert receive()==C['sources'];t=time.monotonic()
  with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as f:
   for jj in range(C['cap']):
    n=panel('practice',jj);waves=jj+1;elapsed=time.monotonic()-t;V.write(f,dict(waves=waves,seconds=elapsed,paired_credits_this_wave=n,action=cost['practice']['runs'],reference=cost['practice']['reference']))
    for sec in (600,1200):
     if elapsed>=sec and sec not in marks:call('mark',(f'minute_{sec//60}',waves));marks[sec]=[waves,elapsed]
    if elapsed>=C['seconds']:break
  put(r/'practice_end.json',dict(waves=waves,seconds=elapsed,marks=marks));call('mark',('last',waves))
  for q in range(C['trial_panels']):panel('trial',q)
  call('freeze',None)
  for q in range(C['blind_panels']):panel('blind',q)
  call('exit',None)
  for p in ps:p.join()
  ok=all(p.exitcode==0 for p in ps)
 finally:
  if not ok:
   for p in ps:
    if p.is_alive():p.terminate()
  for p in ps:p.join()
  for c in cs:c.close()
  put(r/'exit.json',dict(complete=ok,online_seconds=elapsed,wall_seconds=time.monotonic()-t0,waves=waves,cost=cost))
 if not ok:raise RuntimeError('Incomplete V400 run.')
if __name__=='__main__':main()
