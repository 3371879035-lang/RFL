from pathlib import Path
import sys
E=Path(__file__).resolve().parent;ROOT=E.parents[2];PRE=E.parent/'disagreement_practice_v365';sys.path[:0]=[str(PRE),str(ROOT/'src')]
import base365b as old
from base365b import B,np,torch,read,save,log,io,gzip,time,traceback,Counter,ProcessPoolExecutor,HIST,V,rd,slates,representatives,draw,whole
from rfl_consequential_disagreement_v366 import Consequence,ask,account
C=read(E/'contract.json');R=E/'run1';FIT=R/'fit';EV=R/'native';K=C['histories'];METHOD=C['methods'];N=C['questions']
def lottery(i,b,k):return np.random.default_rng(np.random.SeedSequence([C['lottery_seed'],i,b,K.index(k)]))
