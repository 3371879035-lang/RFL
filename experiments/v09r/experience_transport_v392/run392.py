from practice392 import *
import argparse,multiprocessing as mp,time,traceback
def worker(i,c,r,pipe):
 try:
  m=Study(i,c,r);pipe.send(('ok',i))
  while True:
   what,j=pipe.recv()
   if what=='practice':pipe.send(('ok',m.block('practice',j)));continue
   if what=='mark':m.snap('time_'+str(j));pipe.send(('ok',i));continue
   assert what=='finish';m.snap('frozen');out=[m.block('trial',0)];put(m.d/'whole_before_blind.json',m.trial)
   for k in range(c['blind_panels']):out.append(m.block('blind',k))
   pipe.send(('ok',out));return
 except BaseException:
  err=traceback.format_exc();(r/f'error_{i}.txt').write_text(err,encoding='utf8');pipe.send(('error',err));raise
 finally:pipe.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;c=js(OLD/'run1/start.json')['cfg'];c.update(js(E/'contract.json'));r=E/('wire1' if w else 'run1');r.mkdir()
 if w:c.update(sources=[3],waves=8,seconds=9999,pool=14,phases=dict(practice=180,trial=240,blind=240),starts=dict(practice=1751000000,trial=1757000000,blind=1763000000),warm_steps=24,updates=2,credit=750,blind_panels=1,seed=39299083,lottery=39299891)
 inputs=[E/f for f in ('MODEL.md','contract.json','common392.py','learner392.py','practice392.py','run392.py','archive/index.json')]+[OLD/f for f in ('field391.py','program391.py','run1/train_end.json')];put(r/'start.json',dict(cfg=c,pins={str(p.relative_to(E.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}));ctx=mp.get_context('spawn');pairs=[];jobs=[];ok=False;waves=0;marks={};spent=0;tot=defaultdict(Counter);t=time.monotonic()
 def collect():
  out=[]
  for q in pairs:
   l,v=q.recv()
   if l!='ok':raise RuntimeError(v)
   out.append(v)
  return out
 def send(a,b):
  for p in pairs:p.send((a,b))
 try:
  for i in c['sources']:
   p,q=ctx.Pipe();j=ctx.Process(target=worker,args=(i,c,r,q));j.start();q.close();jobs.append(j);pairs.append(p)
  assert collect()==c['sources'];start=time.monotonic()
  with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as f:
   while waves<c['waves']:
    send('practice',waves)
    for part,co in collect():tot[part].update(co)
    waves+=1;spent=time.monotonic()-start;f.write(json.dumps(dict(waves=waves,seconds=spent,part=part,paid=tot['discover']['physical_routes']))+'\n')
    for sec in (600,1200):
     if spent>=sec and sec not in marks:
      send('mark',sec);collect();marks[sec]=dict(waves=waves,seconds=spent)
    if spent>=c['seconds']:break
  put(r/'train_end.json',dict(waves=waves,seconds=spent,marks=marks));send('finish',0)
  for oo in collect():
   for part,co in oo:tot[part].update(co)
  for j in jobs:j.join()
  ok=all(j.exitcode==0 for j in jobs)
 finally:
  if not ok:
   for j in jobs:
    if j.is_alive():j.terminate()
   for j in jobs:j.join()
  for p in pairs:p.close()
  put(r/'exit.json',dict(complete=ok,seconds=spent,waves=waves,wall_seconds=time.monotonic()-t,totals=tot))
 assert ok
if __name__=='__main__':main()
