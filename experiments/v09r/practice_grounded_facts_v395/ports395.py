from pathlib import Path
import sys,json,gzip,itertools,collections
ROOT=Path(__file__).resolve().parent;LAST=ROOT.parent/'counterexample_repair_v394';sys.path.insert(0,str(LAST))
from world394 import World,Native,K,B,np,torch,js,arr,put,npz,write,filehash,hashcode,apply,XN
from app_world394 import basis
from app_net394 import pred
from duel394 import init as init394
from collections import Counter,defaultdict
def uof(b,z,g):return -1 if int(b)&~int(z) else int(bool(int(z)&~int(b)&int(g)))
LOOKS=('heat','intake','slack','remaining','ready_count','ready_work','next_release')
FN=[f't{t}/reached' for t in (5,6,7)]+[f't{t}/executed_{a}' for t in (4,5) for a in range(4)]+[f't{t}/{n}' for t in (5,6,7) for n in LOOKS+tuple('default_'+str(a) for a in range(4))]
def factual(tr):
 f=[float(len(tr)>t) for t in (5,6,7)]
 for t in (4,5):f+=([float(tr[t][2]==a) for a in range(4)] if t<len(tr) else [np.nan]*4)
 for t in (5,6,7):
  if t<len(tr):o,nom,_=tr[t];f+=list(map(float,o[1:8]))+[float(nom==a) for a in range(4)]
  else:f+=[np.nan]*11
 return np.array(f,np.float32)
class Log:
 def __init__(self,stream):self.stream=stream;self.fact={}
 def write(self,v):
  self.stream.write(v)
  if v.startswith('["finished",'):
   q=json.loads(v);self.fact[q[1]]=factual(q[8])
def stored_paths(d):
 out={}
 with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
  for l in f:
   if l.startswith('["finished",'):
    q=json.loads(l);out[q[1]]=(q[7],factual(q[8]),q[4],q[3],q[2])
 return out
class View:
 def __init__(self,z,lib,prior):
  ret,raw,ops,ix,ps,x=basis(z,lib);self.program={-1:ret,**dict(enumerate(ops))};self.z=z;self.n=len(z['ids']);v=pred(prior,x)[:,0] if len(x) else [];self.options=[];self.val=[];self.pairs=[];self.of=[];self.meta=[];xs=[];di=[];go=[];gr=[];feat0=z['x'];assert feat0.shape[1]==len(XN)
  for h in range(self.n):
   aa=[-1]+[int(ps[t,1]) for t in ix.get(h,[])];pv={-1:0.,**{int(ps[t,1]):float(v[t]) for t in ix.get(h,[])}};self.options.append(aa);self.val.append(pv);mr={}
   for op in aa:
    ac,rule=apply(self.program[op],feat0[h],int(z['base'][h]),z['legal'][h]);la=rule['v'] if rule else -1;mr[op]=np.r_[np.eye(4)[op+1],np.eye(4)[ac],np.eye(5)[la+1],bool(rule and rule['after'])]
   pp=[]
   for a,b in itertools.combinations(aa,2):
    ix0=len(xs);pp.append(ix0);self.meta.append((h,a,b));xs.append(np.r_[feat0[h],mr[a],mr[b]]);di.append(pv[a]-pv[b]);go.append(int(z['g'][h]));gr.append((a+1)*4+(b+1));self.pairs.append((a,b))
   self.of.append(pp)
  self.x=np.array(xs,np.float32).reshape(-1,len(XN)+28);self.v=np.array(di,np.float32);self.g=np.array(go,int);self.r=np.array(gr,int);self.pos={t:j for j,t in enumerate(self.meta)}
 def command(self,ds,locked=False):
  ans=[];rk=[]
  for h,opts in enumerate(self.options):
   old=max(opts,key=self.val[h].get);vv={a:0. for a in opts}
   for j in self.of[h]:
    a,b=self.pairs[j];vv[a]+=float(ds[j]);vv[b]-=float(ds[j])
   best=max(opts,key=vv.get);rk.append(best)
   if locked:best=-1 if old==-1 else max(opts[1:],key=vv.get)
   ans.append(best)
  return np.array(ans,int),np.array(rk,int)
def srow(v,h,a,b,bit0,bita,bitb,fa,fb):
 if a>b:a,b=b,a;bita,bitb=bitb,bita;fa,fb=fb,fa
 j=v.pos[h,a,b];return [v.x[j],v.v[j],v.g[j],v.r[j],int(v.z['ids'][h]),int(bit0)*16+int(bita)*4+int(bitb),fa-fb]
KEYS=('x','v','g','pair','root','T','F')
def pack(rows):return {k:np.array(v,dtype=np.float32 if k in ('x','v','F') else np.int64) for k,v in zip(KEYS,zip(*rows))}
def combined(old,addition):return {k:np.concatenate([old[k],addition[k]]) for k in KEYS} if addition else old
def pubz(p,k):return {n[2:]:v for n,v in p.items() if n.startswith(k+'_')}
def extract(i):
 L=js(LAST/'app1'/str(i)/'library.json');prior={k:init394(i,k)['augmented'] for k in K};R={k:[] for k in K};count=Counter();base=ROOT/'inherited_training';logical={}
 for study,n in [('app1',js(LAST/'app1/start.json')['cfg']['train_panels']),('duel1',js(LAST/'duel1/start.json')['cfg']['train_panels'])]:
  for j in range(n):
   d=LAST/study/str(i)/f'{j:03}_practice';zz=arr(d/'public_before.npz');out=stored_paths(d);old=js(d/'ordinary.json');ab=js(d/('paired_feedback.json' if study=='app1' else 'actual_comparisons.json'));bl=js(d/'paid_before_comparison.json') if study=='duel1' else {}
   for k in K:
    z=pubz(zz,k);V=View(z,L[k],prior[k])
    def row(h,a,b,pa,pb):
     rec=old[k][h];w=rec['b'] if study=='app1' else rec['B'];bit0,_,root,h0,kk=out[w['id']];ba,fa,rt,ha,ka=out[pa['id']];bb,fb,rt2,hb,kb=out[pb['id']];assert (rt,ha,ka)==(rt2,hb,kb)==(root,h0,kk)==(int(z['ids'][h]),h,k) and [bit0,ba,bb]==[w['bit'],pa['bit'],pb['bit']];R[k].append(srow(V,h,a,b,bit0,ba,bb,fa,fb));count[study+'/'+k]+=1
    if study=='app1':
     for q in ab[k].values():
      h=q['h'];row(h,-1,q['candidate'],old[k][h]['base'],q['path'])
    else:
     p={(h,a):ep for h,a,_,ep in ab[k]}
     for init in bl[k]:
      h=init['same'];a=init['a'];b=init['b'];row(h,a,b,p[h,a],p[h,b])
 for k,ls in R.items():npz(base/(str(i)+k+'.npz'),**pack(ls));logical[k]=len(ls)
 put(base/(str(i)+'.json'),dict(source=i,count=count,rows=logical,scope='V394 training partitions only; same paired start and two actual paths plus reference for every row'));return i
if __name__=='__main__':
 from concurrent.futures import ProcessPoolExecutor
 (ROOT/'inherited_training').mkdir()
 with ProcessPoolExecutor(max_workers=6) as pool:
  for v in pool.map(extract,range(8)):print('source',v,flush=True)

