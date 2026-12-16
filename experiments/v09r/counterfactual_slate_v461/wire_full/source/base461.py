from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'native_proposals_v460'
sys.path.insert(0,str(OLD))
import field460 as old
from shallow460 import *
ROOT461=Path(__file__).resolve().parent
TRAIN=OLD/'run_30m_20261211';WEIGHTS=TRAIN/'ck'/'final.pt'
SHA='fbf3fabb65c19fd28b192277c3dde62519e698242129db18ea0651ef7da58b91'
SETBASE={'hyp461_field':1070*10**12,'wire461_field':1110*10**12,'flow461_field':1111*10**12}
W.BASES.update(SETBASE)
ROLES=('test_leader','test_challenger','test_other','compare_hold_test_leader','compare_hold_test_other')
def role(q,a):return (3 if q==1 else 4) if a==0 else (0 if q==1 else 1 if q==a else 2)
def conditioned(pr,tbl,r):
    tmp=pr[...,None,:]*tbl['ratio'][r]
    return tmp/tmp.sum(-1,keepdims=True)
def tabread():
    z=p.rd(ROOT461/'training_likelihood.json');return {k:np.array(z[k]) for k in ('ratio','prior')}
