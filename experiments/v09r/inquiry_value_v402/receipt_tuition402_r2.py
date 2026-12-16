from receipt402_r2 import *
from pathlib import Path
import json,gzip,sys,hashlib
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
def one(t):
 i,home,out,c=t;res=[];ls={k:[LS(),LS(),LS()] for k in 'UT'};hist={k:[0,0,0] for k in 'UT'}
 for w in range(c['waves']):
  d=home/str(i)/f'{w:03}_practice';ds={k:json.loads((d/(k+'_record.json')).read_bytes())['failures'] for k in 'UT'};wanted={k:set(j for z in ds[k] for j in z['receipts'][0][1:]) for k in 'UT'};raw={k:{} for k in 'UT'}
  with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as g:
   for l in g:
    # First parse only actual episode lines. No audit state outside public trajectory and actual submitted requests goes to the regressor.
    if ',"episode",' not in l[:65]:continue
    row=json.loads(l);k=row[0]
    if row[3] in wanted[k]:raw[k][row[3]]={'tr':row[9],'sub':row[10]}
  for k in 'UT':
   for z in ds[k]:
    c0=z['alias'];pairs=np.array(z['pairs']);Y=np.array(z['table']);m,A,R=map(np.asarray,(z['prior'],z['C'],z['R']));p,f=design(m,A,R,c0,pairs,Y[0]);sr=z['receipts'][0][1:];cache={s:summary(raw[k][s]) for s in set(sr)};ev=[]
    for a,b in pairs:
     ll,rr=raw[k][sr[a]],raw[k][sr[b]];at,bt=ll['tr'][4:],rr['tr'][4:];L=min(len(at),len(bt));di=np.array([at[t]!=bt[t] for t in range(L)]);req=np.array([ll['sub'][4+t]!=rr['sub'][4+t] for t in range(L)]);ev.append(np.r_[cache[sr[a]]-cache[sr[b]],di.mean(),req.mean(),(np.argmax(di)+1)/(L+1) if di.any() else 0.,float(len(at)!=len(bt))]);hist[k][1]+=1;hist[k][2]+=int(Y[0,a]==Y[0,b] and (di.any() or len(at)!=len(bt)))
    fact,pl=extra(f,np.array(ev));t=Y[2]-Y[2,0]-(p-p[:,:1]);ww=np.ones(len(f))/len(f)
    for model,x in zip(ls[k],(f,fact,pl)):model.add(x,t,ww)
    hist[k][0]+=1
 for k in 'UT':
  np.savez(out/f'{i}{k}.npz',**{f'w{j}':z.seal(c['ridge']) for j,z in enumerate(ls[k])});res.append(dict(source=i,k=k,roots=hist[k][0],pairs=hist[k][1],equal_scores_distinct_trace=hist[k][2]))
 return res
if __name__=='__main__':
 c=json.loads((P/'receipt_contract.json').read_bytes());out=P/sys.argv[1];out.mkdir();S=[3] if '--wire' in sys.argv else range(8);home=P/('wire1' if '--wire' in sys.argv else 'run1')
 if '--wire' in sys.argv:c['waves']=2
 with ProcessPoolExecutor(min(4,len(S))) as ex:r=sum(list(ex.map(one,[(i,home,out,c) for i in S])),[])
 (out/'fit.json').write_text(json.dumps(r),encoding='utf8');print(r)

