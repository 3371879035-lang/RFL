from features483 import *
def key(q):
 # transfer operation family, not absolute coordinates
 return (q[6],q[9],*q[12:])
def raw_sig(z,q,di):
 t,a=di
 if t<0:return ('baseline',)
 row=z['spatial'][t];h=int(z['spatial'][t-1,4]%8) if t else 0
 rel=[tuple(z['spatial'][t-1,j:j+2]) for j in (7,10) if t and z['spatial'][t-1,j+2]]
 sector=-1
 if rel:
  p=min(rel,key=lambda p:max(map(abs,p)));sector=((int((dirs@p/np.linalg.norm(dirs,axis=1)).argmax())-h)%8)//2
 return (min(2,int(sum(row[13:21:2]>=4))),sector,int(row[21]),*((k-h)%8 if 0<=k<8 else k for k in key(q)),int(a>=8))

# Exact operator semantics retained. Coarsen public preconditions only.
def code(raw,k):
 if len(raw)==1:return tuple(raw)
 return tuple(a for j,a in enumerate(raw) if j>=3 or j in ((0,1,2),(0,2),(2,),(0,),())[k])
@functools.lru_cache(None)
def selected():return read('grain.json')['selected']
def signature(z,q,di):return code(raw_sig(z,q,di),selected())
def sample(r):
 chunks=[];cost=0
 for j in range(5):
  c=context(r,j);q=incumbent(c);v=roll(c,0,q,receipt=True);pool=candidates(v,q);cost+=v['n']
  candidates0=select_diverse(pool,8,random.Random(r+j));rows=[]
  def measure(a):
   nonlocal cost
   trials=[roll(c,t,a) for t in range(31,39)]
   cost+=sum(l['n'] for l in trials)
   return sum(l['y'][2] for l in trials)
  base0=measure(q)
  for a in candidates0:
   rows.append([raw_sig(v,a,pool[a]),measure(a)])
  chunks.append([base0,rows])
 return dict(r=r,chunks=chunks,cost=cost)
def compare(data,k):
 hits=flips=n=0;diff=0
 for row in data:
  table={}
  for base,acts in row['chunks']:
   current={}
   for key,y in acts:
    c=code(key,k);current.setdefault(c,[]).append((y-base)/8)
   for c,z in current.items():
    n+=1;b=np.mean(z)
    if c in table:
     a=np.mean(table[c]);hits+=1
     flips+=int(a*b<0 and min(abs(a),abs(b))>=.25)
     diff+=b*b-(b-a/2)**2
    table.setdefault(c,[]).append(b)
 return dict(k=k,n=n,hits=hits,flips=flips,score=(diff-flips)/n)
if __name__=='__main__':
 d=pool(sample,roots('sig'),8);put('grain_sample.json',d)
 scores=[compare(d,i) for i in range(5)]
 k=max(scores,key=lambda g:g['score'])['k']
 print(scores,k);put('grain.json',dict(scores=scores,selected=k))
