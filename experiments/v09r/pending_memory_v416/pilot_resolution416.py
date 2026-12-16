"""Descriptive after the blind comparison. What could repeating an unselected disturbance reveal?
Uses the already collected, practice-validation panels' full public receipts. No alternate policy fit / no blind rerun."""
from pathlib import Path
import itertools
import numpy as np
from summarize416 import read,wr
P=Path(__file__).resolve().parent
def main():
 y=[];o=[]
 for path in sorted((P/'practice1').glob('practice_*.npz')):
  with np.load(path,allow_pickle=False) as z:
   hold=z['waves']%8==7;o.extend(z['obs'][hold,:,:,1]);y.extend(z['judges'][hold])
 o=np.asarray(o).transpose(0,2,1).reshape(-1,4);y=np.asarray(y).mean(1).reshape(-1);assert len(y)==read(P/'fit1'/'exit.json')['validation']*2
 rows={}
 for nm,ix in [('favorable',y>0),('neutral',y==0),('unfavorable',y<0)]:
  v=o[ix];pos=v>0;neg=v<0;d=dict(candidate_sides=len(v),both_plus_minus=int(np.sum(pos.any(1)&neg.any(1))),no_positive_in_four=int((~pos.any(1)).sum()),no_sign_in_four=int((~(v!=0).any(1)).sum()))
  for sz in (1,2,3,4):
   comb=list(itertools.combinations(range(4),sz))
   d['some_positive_'+str(sz)]=sum(int(pos[:,a].any(1).sum()) for a in comb)/(len(v)*len(comb))
   d['some_negative_'+str(sz)]=sum(int(neg[:,a].any(1).sum()) for a in comb)/(len(v)*len(comb))
  rows[nm]=d
 wr(P/'exam1'/'practice_observability.json',dict(source='practice validation only; not policy blind evidence',stats=rows));print(rows)
if __name__=='__main__':main()

