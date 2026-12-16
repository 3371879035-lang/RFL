"""Fit value-of-recheck from past, actually executed branches. Future visits are targets, never actor inputs."""
from infra412 import *
from memory412 import *
from collections import deque,defaultdict
def loadraw(dp):
 raw={}
 with gzip.open(dp/'native.jsonl.gz','rb') as f:
  for line in f:
   # Judge's four teaching visits already stored; not needed to construct features. Only read old and actual trio/extra trajectories here.
   if b',"fresh_teaching",' in line or b',"teaching_visits",' in line:continue
   v=json.loads(line)
   if v[2] in ('edit','episode','ref'):raw[v[0],v[3]]=v
 return raw
def fp_from(raw,k,r,t,j):
 base=raw[k,t['ids'][0]];e=raw[k,t['ids'][2][str(j)]];v=t['y'][str(j)]
 assert reconstruct(base,raw[k,t['ids'][1]],e,r['opts'][j],r['g'])==v
 return fingerprint(base[9],e[12],r['opts'][j],v)
def extract(r,k,raw,md,w):
 o=np.asarray(r['first_test']['y'][str(r['q'])]);y=np.asarray(r['second_test']['y'][str(r['s'])]);ct=Context(raw[k,r['first'][0]][9],r['g'],r['opts'],*md);case=Question(ct,o,y);sc=case.score(w,'full');h=pack_public(ct,sc,case.pick(sc),o,y);assert h['q']==r['q'] and h['s']==r['s']
 b=r['b'];ts=[r['third'],r['extra']];tapes=np.array([[t['y'][str(j)] for j in range(6)] for t in ts]);fps=np.array([[fp_from(raw,k,r,t,j) for j in range(6)] for t in ts]);fp0=fp_from(raw,k,r,r['first_test'],r['q']);fp1=fp_from(raw,k,r,r['second_test'],r['s']);Y=np.mean([[t['y'][str(j)][1] for j in range(6)] for t in r['future']],0)
 return h,b,tapes,fps,fp0,fp1,Y
class Sufficient:
 def __init__(self):self.m={};self.buf=defaultdict(list);self.n=Counter();self.w=Counter();self.cost=0.;self.roots=0
 def add(self,name,x,y,other,weight):
  self.buf[name].append((x,y,other,weight));self.n[name]+=1;self.w[name]+=weight
  if len(self.buf[name])>=256:self.flush(name)
 def flush(self,name):
  if not self.buf[name]:return
  x,y,d,w=zip(*self.buf[name]);x=np.asarray(x);y=np.asarray(y);d=np.asarray(d);sw=np.array(w)[:,None];wx=(x*sw).T
  a=[wx@x,wx@y,wx@d]
  if name not in self.m:self.m[name]=a
  else:
   for b,v in zip(self.m[name],a):b+=v
  self.buf[name]=[]
 def finish(self,path):
  for n in list(self.buf):self.flush(n)
  z=dict(roots=self.roots,cost=self.cost)
  for k,arr in self.m.items():
   for j,n in enumerate(('gram','xy','cross')):z[k+'_'+n]=arr[j]
  with path.open('xb') as f:np.savez_compressed(f,**z)
def teach(S,past,i,h,oldb,tapes,fps,fp0,fp1,Y,ct):
 q,s,b0=h['q'],h['s'],h['b0'];e=keep2(h);pay=lambda a:Y[a] if a>=0 else 0.;X=np.stack([local(h,j) for j in range(6)]);Z=np.array([[pay(keep3(h,j,tapes[v,j]))-pay(e) for j in range(6)] for v in range(2)]);S.cost+=Z[:,b0].mean();S.roots+=1
 for j in range(6):S.add('local',X[j],[Z[:,j].mean()],[],1/6)
 for v in range(2):
  pool=[m for root in past[v] for m in root];ls=links(pool,h)
  if ls:
   ct['receivers_with_link_views']+=1;weight=.5/len(ls)
   for l in ls:
    m=l['mem'];j=l['j'];obs=tapes[v,j];xf=fps[v,j];pre=m['label']
    S.add('pair',l['pair'],[Z[v,j]-Z[v,b0],float(obs[1]>0),float(obs[0]==3 and obs[1]==0)],X[j]-X[b0],weight)
    S.add('pre',l['pair'],pre,m['donor'],weight);S.add('post',after_features(l,xf),pre,m['donor'],weight)
  lock=keep3(h,oldb,tapes[v,oldb]);mem=pending(h,oldb,lock,i,[(q,h['o'],fp0),(s,h['y'],fp1),(oldb,tapes[v,oldb],fps[v,oldb])])
  for m in mem:
   j=m['j'];pos=float(tapes[1-v,j,1]>0);m['label']=np.array([Y[j]*pos,pos]);S.add('old',m['donor'],m['label'],[],.5/len(mem));ct['pending_views']+=1;ct['retest_positive_views']+=int(pos);ct['positive_return_value_views']+=int(Y[j]*pos>0);ct['negative_return_value_views']+=int(Y[j]*pos<0)
  past[v].append(mem)
def worker(arg):
 i,out,origin,old,wire=arg;S=Sufficient();md,w=front(i);cnt=Counter()
 past={k:[deque(maxlen=4),deque(maxlen=4)] for k in 'UT'}
 for dp in sorted((origin/'capture'/str(i)).glob('*_practice')):
  raw=loadraw(dp)
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    cnt['ordinary']+=1
    if 'q' not in r:continue
    h,b,ar,fp,f0,f1,Y=extract(r,k,raw,md[k],w);assert keep3(h,b,ar[0,b])==r['keep']
    if not old:assert h['b0']==b
    teach(S,past[k],r['rt'],h,b,ar,fp,f0,f1,Y,cnt);cnt['failures']+=1
 op=out/f'{i}.npz';S.finish(op);return dict(i=i,counts=cnt,n=S.n,w=S.w,sha=sha(op))
def combine(inputs,target):
 tot={}
 for p in inputs:
  with np.load(p,allow_pickle=False) as z:
   for k in z.files:
    if k not in tot:tot[k]=z[k].copy()
    else:tot[k]+=z[k]
 W={}
 for name in ('local','old','pair','pre','post'):
  mat=tot[name+'_gram'];rhs=tot[name+'_xy'].copy()
  if name=='pair':rhs[:,0:1]-=tot[name+'_cross']@W['local']
  if name in ('pre','post'):rhs-=tot[name+'_cross']@W['old']
  W[name]=np.linalg.solve(mat+4*np.eye(len(mat)),rhs)
 W['cost']=tot['cost']/tot['roots']
 with target.open('xb') as f:np.savez_compressed(f,**W)
def main():
 mode,kind,name=sys.argv[1:4];wire=mode=='wire';ids=modes(mode);old=kind=='archive';origin=(OLD/('practice_wire1' if wire else 'practice1') if old else P/('wire_practice1' if wire else 'practice1'));assert read(origin/'exit.json')['complete'];out=P/name;out.mkdir();start=time.monotonic()
 dump(out/'start.json',dict(mode=mode,kind=kind,ids=ids,source_exit=sha(origin/'exit.json'),source_training=None if old else sha(origin/'start.json'),files={v:sha(P/v) for v in ('MODEL.md','PROTOCOL.md','memory412.py','training412.py','infra412.py')}))
 with ProcessPoolExecutor(len(ids)) as pool:rr=list(pool.map(worker,[(i,out,origin,old,wire) for i in ids]))
 pq=[out/f'{i}.npz' for i in ids]
 if not old:
  hist=P/('wire_archive1' if wire else 'archive1');assert read(hist/'exit.json')['complete'];pq+=[hist/f'{i}.npz' for i in ids]
 combine(pq,out/'freeze.npz');dump(out/'exit.json',dict(complete=True,kind=kind,wall=time.monotonic()-start,workers=rr,freeze=sha(out/'freeze.npz'),sufficient_inputs=[sha(f) for f in pq]));print([(r['i'],r['counts']['failures']) for r in rr])
if __name__=='__main__':main()
