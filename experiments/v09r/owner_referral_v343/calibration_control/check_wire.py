"""Stored-only rerender. First results.json stopped on numpy.float32; preserve its exact bytes."""
from pathlib import Path
import json
import numpy as np
from collections import Counter,defaultdict
import torch
from check import study,E,read
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    assert read(E/'run1/exit.json')['complete']
    ss=[study(i) for i in range(8)];p=defaultdict(Counter)
    for s in ss:
        for k,v in s['stats'].items():p[k].update(v)
    dest=Path(__file__).parent/'results_wire.json'
    def wire(x):
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    dest.open('x',encoding='utf8').write(json.dumps(dict(sources=ss,pooled=p,added_episodes=0),default=wire,ensure_ascii=False,allow_nan=False,indent=2))
    print('complete auxiliary stored-only global recalibration; no new environmental episodes')
if __name__=='__main__':main()

