from lab395 import *
import argparse,multiprocessing as mp,time,traceback
def worker(i,c,r,ch):
 try:
  st=Research(i,c,r);ch.send((True,i))
  while True:
   what,j=ch.recv()
   if what=='practice':v=st.block('practice',j)
   elif what=='snap':st.snap('minute_'+str(j));v=i
   else:
    st.snap('frozen');st.fit(10000+j);v=[st.block('trial',0)];put(st.d/'selected_before_holdout.json',st.choice)
    for jj in range(c['blind_panels']):v.append(st.block('blind',jj))
    ch.send((True,v));return
   ch.send((True,v))
 except BaseException:
  err=traceback.format_exc();(r/('error_'+str(i)+'.txt')).write_text(err,encoding='utf8');ch.send((False,err));raise
 finally:ch.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;c=js(LAST/'app1/start.json')['cfg'];c.update(js(ROOT/'contract.json'));r=ROOT/('wire1' if w else 'run1');r.mkdir()
 if w:c.update(sources=[3],epochs=8,fitcap=550,calcap=230,seed=39544113,starts=c['wire_starts'],seconds=600,waves=6,max_waves=6,pool=12,scope_pool=22,paid=5,phases={'practice':180,'trial':190,'blind':200},blind_panels=1)
 pins={f:filehash(ROOT/f) for f in ('MODEL.md','contract.json','belief395.py','ports395.py','lab395.py','run395.py')};put(r/'start.json',dict(cfg=c,pins=pins,inherited={str(i)+k:filehash(ROOT/'inherited_training'/(str(i)+k+'.npz')) for i in c['sources'] for k in K}));cx=mp.get_context('spawn');pp=[];pipes=[];ok=False;cost=defaultdict(Counter);t0=time.monotonic();elapsed=0;n=0;marks={}
 def tx(a,b):
  for p in pipes:p.send((a,b))
 def rx():
  out=[]
  for p in pipes:
   ok,q=p.recv()
   if not ok:raise RuntimeError(q)
   out.append(q)
  return out
 try:
  for i in c['sources']:
   p,q=cx.Pipe();pr=cx.Process(target=worker,args=(i,c,r,q));pr.start();q.close();pp.append(pr);pipes.append(p)
  assert rx()==c['sources'];t1=time.monotonic()
  with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as f:
   while n<c['max_waves']:
    tx('practice',n)
    for stage,cr in rx():cost[stage].update(cr)
    n+=1;elapsed=time.monotonic()-t1;write(f,dict(waves=n,seconds=elapsed,episodes=sum(q['episodes'] for q in cost.values()),steps=sum(q['steps'] for q in cost.values())))
    for t in (600,1200):
     if elapsed>=t and t not in marks:tx('snap',t//60);rx();marks[t]=[n,elapsed]
    if elapsed>=c['seconds']:break
  put(r/'practice_end.json',dict(waves=n,seconds=elapsed,marks=marks));tx('finish',n)
  for chunk in rx():
   for stage,cr in chunk:cost[stage].update(cr)
  for p in pp:p.join()
  ok=all(p.exitcode==0 for p in pp)
 finally:
  if not ok:
   for p in pp:
    if p.is_alive():p.terminate()
  for p in pp:p.join()
  for p in pipes:p.close()
  put(r/'exit.json',dict(complete=ok,practice_seconds=elapsed,wall_seconds=time.monotonic()-t0,waves=n,cost=cost))
 assert ok
if __name__=='__main__':main()

