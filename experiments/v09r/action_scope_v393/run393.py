from study393 import *
import multiprocessing as mp,argparse,time,traceback
def run_one(i,c,r,p):
 try:
  st=Study(i,c,r);p.send(('ok',i))
  while True:
   cmd,j=p.recv()
   if cmd=='practice':p.send(('ok',st.block('practice',j)))
   elif cmd=='snapshot':st.snap('time_'+str(j));p.send(('ok',i))
   else:
    assert cmd=='finish';st.snap('frozen');z=[st.block('trial',0)];put(st.d/'chosen_before_blind.json',st.sel)
    for t in range(c['blind_panels']):z.append(st.block('blind',t))
    p.send(('ok',z));return
 except BaseException:
  a=traceback.format_exc();(r/f'error_{i}.txt').write_text(a,encoding='utf8');p.send(('error',a));raise
 finally:p.close()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;c=js(P392/'run1/start.json')['cfg'];c.update(js(H/'contract.json'));r=H/('wire1' if w else 'run1');r.mkdir()
 if w:c.update(seed=39379649,sources=[3],seconds=9999,waves=8,phases=dict(practice=210,trial=180,blind=180),starts=dict(practice=2051000000,trial=2057000000,blind=2063000000),pool393=12,work393=2,rows_cap=680,blind_panels=1)
 put(r/'start.json',dict(cfg=c,pins={str(p.relative_to(H)):filehash(p) for p in [H/n for n in ('ground393.py','scopes393.py','lab393.py','study393.py','run393.py','contract.json','MODEL.md','memory/index.json')]}));ctx=mp.get_context('spawn');pp=[];pipes=[];ok=False;spent=0.;start0=time.monotonic();cost=defaultdict(Counter);wave=0;marks={}
 def send(a,b):
  for p in pipes:p.send((a,b))
 def get():
  result=[]
  for p in pipes:
   msg,v=p.recv()
   if msg!='ok':raise RuntimeError(v)
   result.append(v)
  return result
 try:
  for i in c['sources']:
   p,q=ctx.Pipe();j=ctx.Process(target=run_one,args=(i,c,r,q));j.start();q.close();pp.append(j);pipes.append(p)
  assert get()==c['sources'];start=time.monotonic()
  with (r/'practice.jsonl').open('x',encoding='utf8',buffering=1) as f:
   while wave<c['waves']:
    send('practice',wave)
    for pt,m in get():cost[pt].update(m)
    wave+=1;spent=time.monotonic()-start;write(f,dict(waves=wave,seconds=spent,part=pt,terminals=sum(q['physical_routes'] for q in cost.values())))
    for t in (600,1200):
     if spent>=t and str(t) not in marks:
      send('snapshot',t);get();marks[str(t)]=dict(waves=wave,seconds=spent)
    if spent>=c['seconds']:break
  put(r/'train_end.json',dict(waves=wave,seconds=spent,marks=marks));send('finish',0)
  for parts in get():
   for pt,m in parts:cost[pt].update(m)
  for j in pp:j.join()
  ok=all(j.exitcode==0 for j in pp)
 finally:
  if not ok:
   for j in pp:
    if j.is_alive():j.terminate()
   for j in pp:j.join()
  for p in pipes:p.close()
  put(r/'exit.json',dict(complete=ok,waves=wave,seconds=spent,wall_seconds=time.monotonic()-start0,cost=cost))
 assert ok
if __name__=='__main__':main()
