"""Post-pilot fixed-root candidate path ablation. Does not enter gates."""
import quick as T
from quick import *
def case(i):
 r=root(P,22,i)
 c,M,q=warm(r)
 z=[]
 for b in range(1,6):
  M,_,nc,_=episode(c,b*10000,q,M,b,'local')
  z.append(nc)
 return z
if __name__=='__main__':
 check();ev=pickle.loads(Path('av2.pkl').read_bytes())
 with Pool(11,initializer=init,initargs=('afit.json',)) as pool:
  y=np.array(list(pool.map(case,range(512),chunksize=4)))
 new=np.array([v['local']['caps'] for v in ev]);clear=np.array([v['clear']['caps'] for v in ev])
 d=(y-new).sum(1);t=dict(old=int((clear-y).sum()),new=int((clear-new).sum()),delta=ci(d),held=ci(d[::2]),seen=ci(d[1::2]))
 print(t);put('menu_effect.json',dict(summary=t,baseline=y.tolist()))
