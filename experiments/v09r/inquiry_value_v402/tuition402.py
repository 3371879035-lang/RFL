from hypothesis402 import *
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json,hashlib,sys
P=Path(__file__).resolve().parent
def one(t):
 i,home,out,c=t;res=[]
 for k in 'UT':
  f=Fit();hs=hashlib.sha256();cnt=0
  for w in range(c['waves']):
   raw=(home/str(i)/f'{w:03}_practice'/(k+'_record.json')).read_bytes();hs.update(raw);rr=json.loads(raw)
   for z in rr['failures']:
    Q=calc(z['alias'],z['pairs'],*map(np.asarray,[z['prior'],z['C'],z['R']]));y=np.asarray(z['table']);f.add(Q['features'],label(Q,y[0],y[2]));cnt+=len(y[0])
  we=f.weights(c['ridge']);np.save(out/f'{i}{k}.npy',we,allow_pickle=False);res.append(dict(source=i,k=k,waves=c['waves'],roots=f.n,archive_digest=hs.hexdigest(),features=len(we)))
 return res
if __name__=='__main__':
 c=json.loads((P/'hypothesis_contract.json').read_bytes());out=P/sys.argv[1];out.mkdir();home=P/'run1';ids=list(range(8))
 with ProcessPoolExecutor(3) as e:z=sum(list(e.map(one,[(i,home,out,c) for i in ids])),[])
 (out/'fit.json').write_text(json.dumps(z),encoding='utf8');print('Paid prequential failure roots:',sum(a['roots'] for a in z),'independent frozen heads:',len(z))

