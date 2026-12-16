from study403 import *
import multiprocessing as mp,traceback
def worker(i,c,out,con):
 try:
  s=Study(i,c,out);con.send((True,i))
  while True:
   op,arg=con.recv()
   if op=='panel':v=s.panel(*arg)
   elif op=='mark':s.mark(*arg);v=None
   elif op=='freeze':s.freeze();v=None
   elif op=='exit':con.send((True,i));break
   else:raise ValueError(op)
   con.send((True,v))
 except BaseException:
  msg=traceback.format_exc();(out/('ERROR_'+str(i)+'.txt')).write_text(msg,encoding='utf8');con.send((False,msg));raise
def main():
 wire='--wire' in sys.argv;r=P/sys.argv[1];r.mkdir();base=j(A/'run1/start.json')['cfg'];c=j(P/'contract.json');base.update({k:v for k,v in c.items() if k not in ('wire','wire_starts')})
 if wire:base.update(c['wire']);base['starts']=c['wire_starts']
 c=base;files=('MODEL.md','contract.json','run403.py','study403.py','learner403.py','process403.py');put(r/'start.json',dict(cfg=c,hashes={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in files}));pc=[];hh=[];tot={ph:Counter() for ph in ('practice','trial','blind')};ctx=mp.get_context('spawn');start=time.monotonic();sec=0.;waves=0;done=False;marks={}
 def recv():
  res=[]
  for l in pc:
   ok,v=l.recv()
   if not ok:raise RuntimeError(v)
   res.append(v)
  return res
 def do(op,arg):
  for u in pc:u.send((op,arg))
  return recv()
 def panel(ph,w):
  for v in do('panel',(ph,w)):tot[ph].update(v)
 try:
  for i in c['sources']:
   a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(i,c,r,b));p.start();b.close();pc.append(a);hh.append(p)
  assert recv()==c['sources'];clock=time.monotonic()
  with (r/'progress.jsonl').open('x',encoding='utf8',buffering=1) as f:
   for w in range(c['cap']):
    panel('practice',w);waves=w+1;sec=time.monotonic()-clock;f.write(json.dumps(dict(waves=waves,seconds=sec,**tot['practice']))+'\n')
    for t in (600,1200):
     if sec>=t and t not in marks:do('mark',(f'min{t//60}',waves));marks[t]=[waves,sec]
    if sec>=c['seconds']:break
  do('mark',('last',waves));put(r/'practice_end.json',dict(waves=waves,seconds=sec,marks=marks))
  for w in range(c['ntrial']):panel('trial',w)
  do('freeze',None)
  for w in range(c['nblind']):panel('blind',w)
  do('exit',None)
  for p in hh:p.join()
  assert all(p.exitcode==0 for p in hh);done=True
 finally:
  if not done:
   for p in hh:
    if p.is_alive():p.terminate()
  for p in hh:p.join()
  for l in pc:l.close()
  put(r/'exit.json',dict(complete=done,seconds=sec,wall=time.monotonic()-start,waves=waves,cost=tot))
if __name__=='__main__':main()

