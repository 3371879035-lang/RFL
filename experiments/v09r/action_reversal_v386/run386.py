from arena386 import *
import time,traceback
from concurrent.futures import ProcessPoolExecutor
def worker(i):
    r=E/'run1'
    try:
        B.setup_cpu();s=Study(i,C,r);s.boot();pt,sc=s.block('trial',0);s.use386={(k,m):(m=='retained385' or sc[k][m]>max(0,sc[k]['retained385'])) for k in K for m in ROLES};save(s.d/'adopt386.json',{k+'_'+m:v for (k,m),v in s.use386.items()})
        pc=Counter()
        for j in range(C['blind_panels']):pc.update(s.block('blind',j)[0])
        return pt,pc
    except BaseException:
        (r/f'failure_{i}.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    r=E/'run1';r.mkdir();ts=time.monotonic();old=D5/'run2';pins=[Path(__file__),E/'arena386.py',E/'crossover386.py',E/'contract.json',E/'MODEL.md',E/'ADMISSION.md',D5/'inquiry385_fixed.py',D5/'arena385_fixed.py',old/'train_end.json']
    for i in C['sources']:pins+= [old/str(i)/f for f in ('frozen385.json','initial_history.npz','adopt.json')]
    save(r/'start.json',dict(cfg=C,pins=B.pin(pins),utc=utc()));ok=False;pt=Counter();pc=Counter()
    try:
        with ProcessPoolExecutor(max_workers=8) as ex:
            for ct,cb in ex.map(worker,C['sources']):pt.update(ct);pc.update(cb)
        ok=True
    finally:save(r/'exit.json',dict(complete=ok,elapsed=time.monotonic()-ts,physical=dict(trial=pt,blind=pc),utc=utc()))
if __name__=='__main__':main()
