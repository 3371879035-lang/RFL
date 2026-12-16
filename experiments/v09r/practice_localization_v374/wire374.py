import run374 as r
from pathlib import Path
import numpy as np
def main():
    r.R=r.E4/'wiring1';r.R.mkdir()
    # No learned scores from this stream; different root ranges and lottery.
    r.C.update(waves=1,blind_panels=1,seed=37400377,lottery=37400381,practice_limit=4,phases={p:120 for p in ('practice','trial','blind')},starts={'practice':286000000,'trial':290000000,'blind':294000000})
    q,t=r.build((np.array([True,False]),np.array([False,True]),np.array([[True,False],[False,True]])),(np.array([False,True]),np.array([True,False]),np.array([[False,True],[True,False]])))
    assert (t!=t[0]).any(axis=(0,2)).tolist()==[True,True] and r.propose(np.zeros(8),range(8),3)==3
    res=r.worker(0)
    assert res['blind']['opened']==120 and res['training']['opened']==240
    r.save(r.R/'exit.json',dict(complete=True,scope='wiring only',training=res['training'],blind=res['blind']))
if __name__=='__main__':main()
