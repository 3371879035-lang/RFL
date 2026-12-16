"""Training-only matched branch and invariance smoke test."""
from fork490 import *
if __name__=='__main__':
 for r in list(roots('fork'))[:4]:
  row=fork(r)
  print(r,len(row['pairs']),row['physical'],flush=True)
