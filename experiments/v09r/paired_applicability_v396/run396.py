from workflow396 import *
import multiprocessing as mp,time,traceback,argparse
def work(i,C,r,wire):
 try:
  st=Study(i,C,r);wire.send((1,i))
  while True:
   task,j=wire.recv()
   if task=='practice':data=st.panel(task,j)
   elif task=='snap':st.snap('minute_'+str(j));data=0
   else:
    st.snap('frozen_retention');st.choice={};data=[st.panel('trial',0)];put(st.out/'chosen_before_blind.json',{k+'/'+a:v for (k,a),v in st.choice.items()});torch.save(dict(retained={nm:dumpmodel(v) for nm,v in st.book.items()},final={k+'/'+a:dumpmodel(v) for (k,a),v in st.objs.items()}),st.out/'trained_units.pt')
    for jj in range(C['blind_panels']):data.append(st.panel('blind',jj))
    wire.send((1,data));return
   wire.send((1,data))
 except BaseException:
  msg=traceback.format_exc();(r/('error_'+str(i)+'.txt')).write_text(msg,encoding='utf8');wire.send((0,msg));raise
 finally:wire.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');x=ap.parse_args().wire;C=js(PRE/'run1/start.json')['cfg'];C.update(js(HERE/'protocol.json'));r=HERE/('wire1' if x else 'run1');r.mkdir()
 if x:C.update(sources=[3],seed=39605211,epochs=8,cycle=3,cap=380,seconds=450,max_waves=4,pool=28,audition_pool=28,pairs=3,blind_panels=1,starts=C['wire_starts'],phases={'practice':180,'trial':250,'blind':230})
 put(r/'start.json',dict(cfg=C,code={f:filehash(HERE/f) for f in ('MODEL.md','protocol.json','data396.py','prepare396.py','learner396.py','questions396.py','workflow396.py','run396.py')},training={str(i)+k:filehash(HERE/'background2'/(str(i)+k+'.npz')) for i in C['sources'] for k in K}))
 con=mp.get_context('spawn');pipes=[];ps=[];t0=time.monotonic();el=0.;n=0;ok=False;marks={};tot=defaultdict(Counter)
 def tx(a,b):
  for p in pipes:p.send((a,b))
 def rx():
  o=[]
  for p in pipes:
   flag,x=p.recv()
   if not flag:raise RuntimeError(x)
   o.append(x)
  return o
 try:
  for i in C['sources']:
   p,q=con.Pipe();w=con.Process(target=work,args=(i,C,r,q));w.start();q.close();ps.append(w);pipes.append(p)
  assert rx()==C['sources'];t1=time.monotonic()
  with (r/'progress.jsonl').open('x',encoding='utf8',buffering=1) as f:
   while n<C['max_waves']:
    tx('practice',n)
    for s,c in rx():tot[s].update(c)
    n+=1;el=time.monotonic()-t1;write(f,dict(waves=n,seconds=el,episodes=sum(c['episodes'] for c in tot.values()),steps=sum(c['steps'] for c in tot.values())))
    for et in (600,1200):
     if et<=el and et not in marks:tx('snap',et//60);rx();marks[et]=[n,el]
    if el>=C['seconds']:break
  put(r/'practice_end.json',dict(waves=n,seconds=el,marks=marks));tx('finish',n)
  for chunk in rx():
   for s,c in chunk:tot[s].update(c)
  for w in ps:w.join()
  ok=all(w.exitcode==0 for w in ps)
 finally:
  if not ok:
   for w in ps:
    if w.is_alive():w.terminate()
  for w in ps:w.join()
  for p in pipes:p.close()
  put(r/'exit.json',dict(complete=ok,waves=n,practice_seconds=el,wall_seconds=time.monotonic()-t0,cost=tot))
 assert ok
if __name__=='__main__':main()
