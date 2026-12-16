from arena387y import *
from concurrent.futures import ProcessPoolExecutor
import argparse,time,traceback
def worker(arg):
    i,cfg,r,parent=arg
    try:
        B.setup_cpu();s=StudyY(i,cfg,r);s.boot(parent);pt,sc=s.block('trial',0)
        s.useY={(k,m):(m=='current' or (m!='mispaired' and sc[k][m]>max(0,sc[k]['current']))) for k in K for m in ROLES};save(s.d/'adopt.json',{k+'_'+m:v for (k,m),v in s.useY.items()})
        pc=Counter()
        for j in range(cfg['blind_panels']):pc.update(s.block('blind',j)[0])
        return pt,pc
    except BaseException:
        (r/f'failure_{i}.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();cfg=dict(C)
    if a.wire:cfg.update(seed=38700173,lottery=38701091,sources=[0],starts=dict(trial=1201000000,blind=1207000000),phases=dict(trial=240,blind=240),blind_panels=1)
    parent=E/('wire1' if a.wire else 'run1');r=E/('ywire1' if a.wire else 'yrun1');r.mkdir();ts=time.monotonic()
    files=[Path(__file__),E/'arena387y.py',E/'yoked387.py',E/'learner387.py',E/'arena387.py',E/'yoked_contract.json',E/'YOKED_MODEL.md',parent/'start.json',parent/'train_end.json',parent/'exit.json']
    assert read(parent/'exit.json')['complete']
    for i in cfg['sources']:files += [parent/str(i)/a for a in ('initial_memory.npz','frozen387.npz')]
    save(r/'start.json',dict(cfg=cfg,parent=parent.name,pins=B.pin(files),utc=utc()));ok=False;ct=Counter();cb=Counter()
    try:
        with ProcessPoolExecutor(max_workers=len(cfg['sources'])) as ex:
            for t,b in ex.map(worker,[(i,cfg,r,parent) for i in cfg['sources']]):ct.update(t);cb.update(b)
        ok=True
    finally:save(r/'exit.json',dict(complete=ok,elapsed=time.monotonic()-ts,physical=dict(trial=ct,blind=cb),utc=utc()))
if __name__=='__main__':main()
