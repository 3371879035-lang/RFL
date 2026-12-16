from source423 import *
from fit422 import model
if __name__=='__main__':
 o=P23/'matched_fit';o.mkdir();blocks=[]
 for src in (P22/'cal1',P23/'cal_matched'):
  for r in read(src/'done.json')['workers']:
   f=src/f"cal_{r['i']}.npz";assert sha(f)==r['sha'];blocks.append(dict(np.load(f)))
 d={k:np.concatenate([r[k] for r in blocks]) for k in blocks[0]};ids=np.arange(len(d['w']));tr=ids[d['w']%5!=4];va=ids[(d['w']%5==4)&(d['fund']>0)];assert not set(d['id'][tr])&set(d['id'][va]);wt=np.where(d['fund']>0,1.,.25);m=np.average(d['X'][tr],axis=0,weights=wt[tr]);s=np.maximum(.03,np.sqrt(np.average((d['X'][tr]-m)**2,axis=0,weights=wt[tr])));m[0]=0;s[0]=1;tick=time.monotonic();best=model(o,'mine',d,tr,va,m.astype('f'),s.astype('f'),wt,False);dump(o/'exit.json',dict(complete=True,model=best,roots=[len(tr)//3,len(va)//3],wall=time.monotonic()-tick,old=sha(P22/'cal1'/'done.json'),new=sha(P23/'cal_matched'/'done.json'),protocol=sha(P23/'MATCHED_DATA.md'),original_fit=sha(P22/'fit422.py')));print(best['best'])
