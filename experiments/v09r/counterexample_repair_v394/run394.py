from study394 import *
import multiprocessing as mp,argparse,traceback
def worker(i,c,r,p):
 try:
  st=Study(i,c,r);p.send(('ok',i))
  while True:
   cmd,j=p.recv()
   if cmd=='practice':p.send(('ok',st.block(cmd,j)))
   elif cmd=='snap':st.snap('min_'+str(j));p.send(('ok',i))
   else:
    st.snap('frozen');out=[st.block('trial',0)];put(st.d/'chosen_before_blind.json',st.selected)
    for h in range(c['blind_panels']):out.append(st.block('blind',h))
    p.send(('ok',out));return
 except BaseException:
  err=traceback.format_exc();(r/('error_'+str(i)+'.txt')).write_text(err,encoding='utf8');p.send(('error',err));raise
 finally:p.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();w=a.wire;c=js(OLD/'run1/start.json')['cfg'];c.update(js(E/'contract.json'));c.update(stride=1000000,side=4100000);r=E/('wire2' if w else 'run1');r.mkdir()
 if w:c.update(seed=39431217,lottery=39431931,sources=[3],seconds=9999,waves=8,starts=dict(practice=2311000000,trial=2321000000,blind=2331000000),phases=dict(practice=210,trial=190,blind=190),pool=12,assess_pool=24,credit=410,blind_panels=1)
 put(r/'start.json',dict(cfg=c,pins={n:filehash(E/n) for n in ('MODEL.md','contract.json','run394.py','world394.py','study394.py','hyp394.py')},priors=filehash(OLD/'fact1/readback_facts2/summary.json')));c0=mp.get_context('spawn');PP=[];pipes=[];ok=False;cost=defaultdict(Counter);t0=time.monotonic();n=0;elapsed=0;marks={}
 def send(c,j):
  for p in pipes:p.send((c,j))
 def get():
  zz=[]
  for p in pipes:
   k,v=p.recv()
   if k!='ok':raise RuntimeError(v)
   zz.append(v)
  return zz
 try:
  for i in c['sources']:
   p,q=c0.Pipe();pr=c0.Process(target=worker,args=(i,c,r,q));pr.start();q.close();PP.append(pr);pipes.append(p)
  assert get()==c['sources'];s=time.monotonic()
  with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as log:
   while n<c['waves']:
    send('practice',n)
    for ph,v in get():cost[ph].update(v)
    n+=1;elapsed=time.monotonic()-s;write(log,dict(waves=n,seconds=elapsed,episodes=sum(v['episodes'] for v in cost.values()),steps=sum(v['steps'] for v in cost.values())))
    for t in (600,1200):
     if elapsed>=t and str(t) not in marks:send('snap',t//60);get();marks[str(t)]=dict(waves=n,seconds=elapsed)
    if elapsed>=c['seconds']:break
  put(r/'practice_end.json',dict(waves=n,seconds=elapsed,marks=marks));send('finish',0)
  for blocks in get():
   for ph,v in blocks:cost[ph].update(v)
  for p in PP:p.join()
  ok=all(v.exitcode==0 for v in PP)
 finally:
  if not ok:
   for proc in PP:
    if proc.is_alive():proc.terminate()
  for proc in PP:proc.join()
  for p in pipes:p.close()
  put(r/'exit.json',dict(complete=ok,waves=n,practice_seconds=elapsed,wall_seconds=time.monotonic()-t0,cost=cost))
 assert ok
if __name__=='__main__':main()

