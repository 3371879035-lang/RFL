from arena388i2 import *
import time,traceback,argparse
from concurrent.futures import ProcessPoolExecutor
def worker(inp):
    i,cfg,r,parent=inp
    try:
        B.setup_cpu();s=Factor(i,cfg,r);s.boot(parent);cost={}
        for ph in ('practice','blind'):
            if ph=='blind':
                width=len(design(np.zeros(10,int),0,0,dict(f=0,cut=0,sg=1),0,1))
                for k in K:s.ask[k].fit(width)
                dump(s.d/'experiment_weights.npz',{k:s.ask[k].W for k in K})
            cc=Counter()
            for j in range(cfg['rounds']):cc.update(s.block(ph,j))
            cost[ph]=cc
        return cost
    except BaseException:
        (r/f'failure_{i}.txt').write_text(traceback.format_exc(),encoding='utf8');raise
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');q=ap.parse_args();cfg=dict(C)
    if q.wire:cfg.update(seed=38800427,lottery=38804861,phases=dict(practice=240,blind=240),starts=dict(practice=1291000000,blind=1297000000),sources=[0],nq=8,rounds=1)
    parent=E/('wire1' if q.wire else 'run1');r=E/('iwire2' if q.wire else 'irun1');r.mkdir();assert read(parent/'exit.json')['complete'];files=[Path(__file__),E/'arena388i2.py',E/'factor_model.py',E/'channels388.py',E/'FACTORS.md',E/'factor_contract.json',parent/'exit.json']+[parent/str(i)/'frozen388.json' for i in cfg['sources']];save(r/'start.json',dict(parent=parent.name,utc=utc(),cfg=cfg,pins=B.pin(files)));s=time.monotonic();ok=False;tot={ph:Counter() for ph in cfg['phases']}
    try:
        with ProcessPoolExecutor(max_workers=len(cfg['sources'])) as ex:
            for row in ex.map(worker,[(i,cfg,r,parent) for i in cfg['sources']]):
                for ph,v in row.items():tot[ph].update(v)
        ok=True
    finally:save(r/'exit.json',dict(complete=ok,physical=tot,elapsed=time.monotonic()-s,utc=utc()))
if __name__=='__main__':main()
