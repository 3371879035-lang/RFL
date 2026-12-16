from study402 import *
import multiprocessing as mp,time,traceback,hashlib,sys
def worker(i,C,r,c):
 try:
  s=Study(i,C,r);c.send((True,i))
  while True:
   op,arg=c.recv()
   if op=='panel':v=s.panel(*arg)
   elif op=='mark':s.mark(*arg);v=None
   elif op=='freeze':s.freeze();v=None
   elif op=='exit':c.send((True,i));break
   else:raise ValueError(op)
   c.send((True,v))
 except BaseException:
  err=traceback.format_exc();(r/f'ERR_{i}.txt').write_text(err,encoding='utf8');c.send((False,err));raise
def main():
 w='--wire' in sys.argv;r=P/sys.argv[1];r.mkdir();C=j(A401/'run1/start.json')['cfg'];F=j(P/'contract.json');C.update({k:v for k,v in F.items() if k not in ('wire','wire_starts')})
 if w:C.update(F['wire']);C['starts']=F['wire_starts']
 files=['MODEL.md','contract.json','native402.py','study402.py','program402.py','learner402.py','run402.py'];put(r/'start.json',dict(cfg=C,files={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in files}));pc=[];hh=[];ctx=mp.get_context('spawn');tot={k:Counter() for k in ['practice','trial','blind']};ok=False;waves=0;sec=0.;t0=time.monotonic();marks={}
 def read():
  a=[]
  for c in pc:
   y,v=c.recv()
   if not y:raise RuntimeError(v)
   a.append(v)
  return a
 def call(op,arg):
  for c in pc:c.send((op,arg))
  return read()
 def panel(ph,n):
  for k in call('panel',(ph,n)):tot[ph].update(k)
 try:
  for i in C['sources']:
   p,c=ctx.Pipe();h=ctx.Process(target=worker,args=(i,C,r,c));h.start();c.close();hh.append(h);pc.append(p)
  assert read()==C['sources'];t=time.monotonic()
  with (r/'progress.jsonl').open('x',encoding='utf8',buffering=1) as f:
   for w0 in range(C['cap']):
    panel('practice',w0);waves=w0+1;sec=time.monotonic()-t;f.write(json.dumps(dict(waves=waves,seconds=sec,episodes=tot['practice']['episodes'],steps=tot['practice']['steps']))+'\n')
    for boundary in [600,1200]:
     if sec>=boundary and boundary not in marks:call('mark',(f'min{boundary//60}',waves));marks[boundary]=[waves,sec]
    if sec>=C['seconds']:break
  put(r/'practice_end.json',dict(waves=waves,seconds=sec,marks=marks));call('mark',('last',waves))
  for n in range(C['ntrial']):panel('trial',n)
  call('freeze',None)
  for n in range(C['nblind']):panel('blind',n)
  call('exit',None)
  for h in hh:h.join()
  assert all(h.exitcode==0 for h in hh);ok=True
 finally:
  if not ok:
   for h in hh:
    if h.is_alive():h.terminate()
  for h in hh:h.join()
  for p in pc:p.close()
  put(r/'exit.json',dict(complete=ok,waves=waves,seconds=sec,wall=time.monotonic()-t0,cost=tot))
if __name__=='__main__':main()
