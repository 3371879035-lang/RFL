from audit547 import *
from check import old
import gzip
def log(q):
 with gzip.open(old(546)/'dev'/f'{q}1.gz','rt') as f:
  for x in f:yield json.loads(x)
C=read('afit.json')['one']['w']
out=[]
for a,b in zip(log('commit'),log('grade'),strict=True):
 if not all(sum(v)>=4 and sum(u)<=2 for v,u in b['evidence']):continue
 info=a.get('changed_mem')
 vals=np.array([sum(v['confirm']) for v in b['options']]);vals-=vals[0]
 if not info:continue
 z=np.array(info['z'])
 t=int(z[-3]>0)+int(z[-2]>0);z=np.delete(z,1)
 vote=np.r_[z,np.outer(np.eye(3)[t],z).ravel()]@C
 m,o=info['M'],info['O'];j=m if vote>0 else o
 out.append([a['r']%2,t,int(m!=o),int(j!=o),int(vals[o]),int(vals[m]),int(vals[j])])
x=np.array(out)
summary={str(k):x[x[:,1]==k].sum(0)[2:].tolist() for k in range(3)}
summary['all']=x.sum(0)[2:].tolist()
print(len(x),summary)
Path('legacy_A.json').write_text(json.dumps(dict(summary=summary,rows=out)))
