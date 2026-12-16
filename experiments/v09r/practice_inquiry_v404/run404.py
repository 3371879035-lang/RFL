from native404 import *
import multiprocessing as mp,traceback
def worker(i,c,out,pipe):
 try:
  s=Study(i,c,out);pipe.send((True,i))
  while True:
   op,arg=pipe.recv()
   if op=='end':pipe.send((True,i));break
   if op=='mark':s.mark(*arg);val=None
   if op=='panel':val=s.panel(*arg)
   pipe.send((True,val))
 except BaseException:
  err=traceback.format_exc();(out/('ERROR_'+str(i)+'.txt')).write_text(err,encoding='utf8');pipe.send((False,err));raise
def main():
 sp=j(P/'contract.json');wire='--wire' in sys.argv;out=P/sys.argv[1];out.mkdir();base=j(PRE/'run1/start.json')['cfg'];base.update({k:v for k,v in sp.items() if k not in ('wire','wire_starts')});base['starts']={**j(PRE/'run1/start.json')['cfg']['starts'],**sp['wire_starts' if wire else 'starts']}
 if wire:base.update(sp['wire'])
 c=base;inp=['contract.json','MODEL.md','adaptive404.py','inquire404.py','warm404.py','native404.py','run404.py'];put(out/'start.json',dict(cfg=c,hashes={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in inp},warm={str(i):hashlib.sha256((P/'warm1'/f'{i}.pkl').read_bytes()).hexdigest() for i in c['sources']}));ctx=mp.get_context('spawn');ps=[];pp=[];cost={ph:Counter() for ph in ('practice','blind')};t=time.monotonic();sec=0;w=0;marks={};complete=False
 def receive():
  y=[]
  for p in pp:
   good,v=p.recv()
   if not good:raise RuntimeError(v)
   y.append(v)
  return y
 def do(op,arg):
  for p in pp:p.send((op,arg))
  return receive()
 def panel(ph,n):
  for v in do('panel',(ph,n)):cost[ph].update(v)
 try:
  for i in c['sources']:
   x,y=ctx.Pipe();p=ctx.Process(target=worker,args=(i,c,out,y));p.start();y.close();ps.append(p);pp.append(x)
  assert receive()==c['sources'];start=time.monotonic()
  with (out/'progress.jsonl').open('x',encoding='utf8',buffering=1) as f:
   for wi in range(c['cap']):
    panel('practice',wi);w=wi+1;sec=time.monotonic()-start;f.write(json.dumps(dict(waves=w,seconds=sec,**cost['practice']))+'\n')
    for m in (600,1200):
     if sec>=m and m not in marks:do('mark',(f'min{m//60}',w));marks[m]=w
    if sec>=c['seconds']:break
  do('mark',('last',w));put(out/'practice_end.json',dict(seconds=sec,waves=w,marks=marks))
  for n in range(c['blind_panels']):panel('blind',n)
  do('end',None)
  for p in ps:p.join()
  assert all(p.exitcode==0 for p in ps);complete=True
 finally:
  if not complete:
   for p in ps:
    if p.is_alive():p.terminate()
  for p in ps:p.join()
  for p in pp:p.close()
  put(out/'exit.json',dict(complete=complete,wall=time.monotonic()-t,seconds=sec,waves=w,cost=cost))
if __name__=='__main__':main()
