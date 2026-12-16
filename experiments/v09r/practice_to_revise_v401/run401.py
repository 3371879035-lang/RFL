from study401 import *
import argparse,multiprocessing as mp,traceback,hashlib
def worker(i,C,r,pipe):
 try:
  s=Study(i,C,r);pipe.send((True,i))
  while True:
   op,arg=pipe.recv()
   if op=='panel':v=s.panel(*arg)
   elif op=='mark':s.mark(*arg);v=None
   elif op=='freeze':s.freeze();v=None
   elif op=='exit':pipe.send((True,i));return
   else:raise ValueError(op)
   pipe.send((True,v))
 except BaseException:
  txt=traceback.format_exc();(r/f'ERROR_{i}.txt').write_text(txt,encoding='utf8');pipe.send((False,txt));raise
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;C=j(OLD/'run2/start.json')['cfg'];C.update(j(P/'contract.json'));r=P/('wire1' if w else 'run1');r.mkdir()
 if w:C.update(sources=[3],workers=1,starts=C['wire_starts'],seconds=C['wire_seconds'],cap=C['wire_cap'],practice_pool=45,eval_pool=44,review_cases=2,study_cases=2,scouts=4,eval_cases=4,block=2,n_trial=1,n_blind=1,held_repeats=2,warm_updates=16,updates=4)
 src=('MODEL.md','contract.json','cache401.py','policy401.py','learn401.py','interpret401.py','plant401.py','study401.py','run401.py');put(r/'start.json',dict(cfg=C,files={s:hashlib.sha256((P/s).read_bytes()).hexdigest() for s in src}));workers=[];pipes=[];ctx=mp.get_context('spawn');cost={k:Counter() for k in ['practice','trial','blind']};ok=False;waves=0;elapsed=0.;t0=time.monotonic();marks={}
 def read():
  ans=[]
  for c in pipes:
   good,v=c.recv()
   if not good:raise RuntimeError(v)
   ans.append(v)
  return ans
 def call(op,arg):
  for c in pipes:c.send((op,arg))
  return read()
 def panel(phase,n):
  for cc in call('panel',(phase,n)):cost[phase].update(cc)
 try:
  for i in C['sources']:
   p,c=ctx.Pipe();h=ctx.Process(target=worker,args=(i,C,r,c));h.start();c.close();workers.append(h);pipes.append(p)
  assert read()==C['sources'];t=time.monotonic()
  with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as f:
   for n in range(C['cap']):
    panel('practice',n);waves=n+1;elapsed=time.monotonic()-t;f.write(json.dumps(dict(waves=waves,seconds=elapsed,episodes=cost['practice']['episodes'],steps=cost['practice']['steps']))+'\n')
    for x in [600,1200]:
     if elapsed>=x and x not in marks:call('mark',(f'minute_{x//60}',waves));marks[x]=[waves,elapsed]
    if elapsed>=C['seconds']:break
  put(r/'practice_end.json',dict(waves=waves,seconds=elapsed,marks=marks));call('mark',('last',waves))
  for n in range(C['n_trial']):panel('trial',n)
  call('freeze',None)
  for n in range(C['n_blind']):panel('blind',n)
  call('exit',None)
  for h in workers:h.join()
  assert all(h.exitcode==0 for h in workers);ok=True
 finally:
  if not ok:
   for h in workers:
    if h.is_alive():h.terminate()
  for h in workers:h.join()
  for p in pipes:p.close()
  put(r/'exit.json',dict(complete=ok,waves=waves,online_seconds=elapsed,wall_seconds=time.monotonic()-t0,cost=cost))
if __name__=='__main__':main()

