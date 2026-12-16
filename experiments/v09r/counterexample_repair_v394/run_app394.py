from app_world394 import *
from concurrent.futures import ProcessPoolExecutor
import sys,argparse,time
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();s=time.monotonic();w=a.wire;r=E/('app_wire1' if w else 'app1');r.mkdir();c=js(E/'run1/start.json')['cfg'];cx=js(E/'applicability_contract.json');c.update(cx);c['lottery']=cx['rng']+101
 if w:c.update(sources=[3],train_panels=3,phases=dict(practice=310,trial=390,blind=410),blind_panels=1,starts=c['wire_starts'],nuisance_updates=24,final_updates=36,workers=1)
 put(r/'start.json',dict(cfg=c,trained_from='V394 own directed minute-10 complete program/hypothesis archive; no V394 final read',files={f:filehash(E/f) for f in ('applicability_contract.json','APPLICABILITY.md','app_net394.py','app_world394.py','run_app394.py','world394.py','hyp394.py')}));ok=False
 try:
  with ProcessPoolExecutor(max_workers=c['workers']) as ex:
   for i in ex.map(one_source,[(i,c,r) for i in c['sources']]):print('finished',i,flush=True)
  ok=True
 finally:put(r/'exit.json',dict(complete=ok,wall_seconds=time.monotonic()-s))
if __name__=='__main__':main()

