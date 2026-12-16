"""Only the frozen V250 learner is imported here; not the world or its seeds."""
import sys
from pathlib import Path
import torch

HERE=Path(__file__).resolve().parent
V250=HERE.parent/"factor_trial_v250"
sys.path.insert(0,str(V250))
import program as core

def frozen():
    net=core.FactorNet()
    net.load_state_dict(torch.load(V250/"run1/model.pt",weights_only=True,map_location="cpu"))
    return net

def copy_memory(m):
    n=object.__new__(type(m))
    n.b=m.b; n.h=m.h; n.n=m.n.copy(); n.s=m.s.copy()
    n.logw=m.logw.copy(); n.num_real=m.num_real
    return n
