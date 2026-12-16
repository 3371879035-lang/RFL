from world437 import *
from live437 import Path as Z,pair,later
def main():
 o=HOME/'wire';o.mkdir();(o/'world').mkdir()
 q,j=next(cases(0,'practice',o,Counter()))
 with gzip.open(HOME/'experience'/'witness_0.jsonl.gz','rb') as f:k,raw,z,c=json.loads(f.readline())
 assert q['root']==k['root'] and e.encode(q['r'])==e.encode(k['r'])
 mm,ww,pr,branches,_=panel_one(raw,q['r'],z,c)
 for d,edge in enumerate(ED):
  l,h,m,base=pair(j,24,d);assert m==mm[d]
  for a,lag in enumerate(LAGS):
   zz,cost=later(l,h,q['r'][d//2][0],lag);assert zz==ww[d][a*9:(a+1)*9] and cost-base==pr[d][a]
  for path,mask in zip((l,h),edge):
   path.go(10000);rc=raw['ctrl'][str(mask)];assert path.s.did==[v[2] for v in rc['tr']] and path.s.sub==rc['sub']
   assert all(path.public[t]==v[0]+[v[1]] for t,v in enumerate(rc['tr']))
 wr(o/'done.json',dict(complete=True,root=k['root'],edges=4,wait_cells=108,source=dig(HOME/'live437.py')))
if __name__=='__main__':main()

