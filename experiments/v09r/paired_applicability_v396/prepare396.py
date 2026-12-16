from pathlib import Path
import sys,os,json,gzip
HERE=Path(__file__).resolve().parent;PRE=HERE.parent/'practice_grounded_facts_v395';sys.path.insert(0,str(PRE))
from receipt_data395 import *
from read_signed_learning395 import restore
from signed_head395 import GAIN
from signed395 import Session
from concurrent.futures import ProcessPoolExecutor
from torch import nn
from torch.nn import functional as F
from functools import lru_cache
# index 1 = unchanged per public goal bit; T order B, Zn, Za
TID=np.arange(64);ZN=(TID//4)%4;ZA=TID%4
DEL=((ZA&1)-(ZN&1)+1)*3+((ZA>>1)-(ZN>>1)+1)
EYE9=np.eye(9,dtype=np.float32);SG=EYE9[DEL];PRIOR=PRE/'signed1'
def getprior(i,k):
 q=torch.load(PRIOR/str(i)/'learned_2.pt',map_location='cpu',weights_only=False)[k];return restore(q,12)
def base(model,X,o,g):
 # Same neural weights, t4 plan and current receipt as V395D, compute only its actual and marginalized process forecasts.
 N=len(g);K=model.K;xx=(X-model.mu)/model.sd;code=model.encode(o);ac=np.broadcast_to(np.eye(4,dtype=np.float32)[None,None],(N,K,4,4));cc=np.broadcast_to(np.eye(K,dtype=np.float32)[None,:,None,:],(N,K,4,K));xc=np.broadcast_to(xx[:,None,None,:],(N,K,4,xx.shape[1]));inp=np.concatenate((xc,cc,ac),axis=3)
 out=[];m=model.mods['process']
 with torch.no_grad():
  pi=(model.pnet(torch.tensor(xx))/model.temp).softmax(1).numpy()
  for i in range(0,N,64):
   q=m(torch.tensor(inp[i:i+64]))[...,:64].softmax(-1).numpy();idx=np.arange(len(q));v=q[idx,code[i:i+64]];gg=GAIN[g[i:i+64]];ev=np.einsum('nkaz,nz->nka',q,gg,optimize=True);out.append((v,np.einsum('nk,nka->na',pi[i:i+64],ev)))
 p=np.concatenate([v[0] for v in out]);u=np.concatenate([v[1] for v in out]);prob=p@SG;num=(p*GAIN[g,None,:])@SG
 return prob,num,u,code
def extend(z,m):
 n=len(z['T']);ps=[];ns=[]
 for i in range(0,n,128):
  sl=slice(i,min(n,i+128));pr,nu,*_=base(m,z['x'][sl],z['o'][sl],z['g'][sl]);sel=z['a'][sl];ps.append(pr[np.arange(len(sel)),sel]);ns.append(nu[np.arange(len(sel)),sel])
 return {**z,'p':np.concatenate(ps),'nu':np.concatenate(ns)}
def gather(i):
 C=js(HERE/'protocol.json');mem={k:{} for k in K};counts=Counter();torch.set_num_threads(1);B.setup_cpu();out=HERE/'background2'
 for j in range(*C['archive_waves']):
  d=LAST/'run1'/str(i)/f'{j:03}_practice';f=d/'experienced_interventions.json'
  if not f.exists():continue
  Z=arr(d/'public_before.npz');pay=js(f);phys={}
  with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as s:
   for line in s:
    if line.startswith('["finished",'):
     q=json.loads(line);phys[q[1]]=(q[7],q[8],q[2:5],q[9])
  for k in K:
   z=pubz(Z,k)
   for ar in ('directed','practice'):
    for t in pay[k+'/'+ar]:
     h=t['h'];r=int(z['ids'][h]);ref=phys[t['ref']];assert ref[2]==[k,h,r] and ref[0]==t['B']
     for off in (0,2):
      b,a=[phys[u['id']] for u in t['paths'][off:off+2]];assert b[2]==a[2]==[k,h,r]
      if len(b[1])<=5:continue
      v,n=b[3][4],a[3][5];assert a[3][4]==v and b[3][5]==b[1][5][1];ky=(r,v,n);row=make(z,h,v,n,ref[0],b[:2],a[:2])
      if ky in mem[k]:assert all(np.array_equal(l,r) for l,r in zip(mem[k][ky],row))
      else:mem[k][ky]=row;counts[k]+=1
 for k in K:
  z=packt(list(mem[k].values()));m=getprior(i,k);z=extend(z,m);np.savez_compressed(out/(str(i)+k+'.npz'),**z)
 put(out/(str(i)+'.json'),dict(rows=dict(counts),source=i,archive='V394 training 48..95, absent from frozen V395D first48 and fresh own V395D practice',prior=filehash(PRIOR/str(i)/'learned_2.pt')));return i
if __name__=='__main__':
 (HERE/'background2').mkdir()
 with ProcessPoolExecutor(max_workers=5) as pp:
  for i in pp.map(gather,range(8)):print(i,flush=True)

