from train538 import *
import gzip
from audit538 import ci
from panel538 import writejob,readlog
base=18700000000000000
D=Path('pilot')
cells=('11','01','10','00')
def warm():
 global prev,agent
 old=Path('../consequential_spatial_rfl_v537')
 sys.path.append(str(old.resolve()))
 import space537 as prev
 agent=([weights(old/'dev'/f'{j}r2.npz') for j in range(3)],rd(old/'dev/calibration.json')['r']['coef'])
def entry(i):
 r=root(base,3,i);c=W.context(r)
 m,old,tr,_=prev.block(c,0,W.incumbent(c),[],0,'r',agent)
 new=play(W.context(r,0,1),60000,old)
 h=(m+[packet(old,new,1)])[-L:]
 menus=[proposals(h,j)[0] for j in (0,1)]
 return h,dict(r=r,old=old,warm=tr,v=trace(h,1),Q=menus)
def prepare(i):return entry(i)[1]
def scoring(job):
 row,disc=job;r=row['r'];o=row['old']
 def yy(a,t,j=1):return W.roll(W.context(r,0,j),t,tuple(a))
 Y={};old=[yy(o,t+1000000+(0 if disc else 100)) for t in range(16)]
 def grade(q):
  if tuple(q) not in Y:
   v=old if q==o else [yy(q,t+1000000+(0 if disc else 100)) for t in range(16)]
   Y[tuple(q)]=[[u['y'][2] for u in v],[int(u['actions']!=z['actions']) for u,z in zip(v,old)]]
  return Y[tuple(q)]
 ret=dict(r=r,score=[[grade(q) for q in menu] for menu in row['Q']])
 if disc:
  ret['evidence']=[[[yy(o,2000000+b*100+t,j)['y'][2] for t in range(8)] for j in (0,1)] for b in (0,1)]
  ret['pick']=[int(np.argmax([sum(y) for y,d in m])) for m in ret['score']]
 return ret
def pretrain(cell):
 configure(cell);out=D/cell;out.mkdir()
 with Pool(11) as pool,Pool(3) as learn:
  for k in range(2):
   data={a:[] for a in ARMS}
   jobs=[(str(out),0,k,i,a,base) for i in range(128*k,128*k+128) for a in ARMS]
   with (out/f'practice0{k}.jsonl').open('x') as f:
    for r,a,x,t in pool.map(sample,jobs,chunksize=3):
     data[a].extend(x);f.write(json.dumps([r,a,t])+'\n')
   for a in ARMS:batchfile(out/f'0{a}{k}.data.npz',data[a])
   rec=list(learn.map(fit,[(out,0,k,a,base) for a in ARMS]))
   put(out/f'fit0{k}.json',rec);stamp(cell,'train',k)
def models():
 global nets
 warm()
 nets={(k,a):[weights(D/k/f'0{a}1.npz')] for k in cells for a in ARMS}
def decide(job):
 i,record=job
 h,row=entry(i);assert json.loads(json.dumps(row))==record
 res={'r0':row['r']}
 for k in cells:
  Q=row['Q'][int(k[1])]
  res[k]={}
  for a in ARMS:
   p=predict(nets[k,a],a,h,Q,1)
   j=int(nomination(p,True)) if len(Q)>1 else 0
   res[k][a]=[j,j if delta(p[j])>0 else 0,p[:,[8,1,2]].tolist()]
 return res
if __name__=='__main__':
 D.mkdir()
 files=['PILOT.md','before537.json','pilot538.py','space538.py','world538.py','train538.py','policy538.dll','wire.json','select538.py']
 put(D/'lock.json',{p:digest(p) for p in files});stamp('pilot lock')
 with Pool(11,initializer=warm) as p:writejob(p,D/'entry.gz',prepare,range(512),512)
 rows=list(readlog(D/'entry.gz'));put(D/'menus.json',dict(sha=digest(D/'entry.gz')))
 with Pool(11) as p:writejob(p,D/'discovery.gz',scoring,[(r,True) for r in rows],512)
 put(D/'picks.json',dict(sha=digest(D/'discovery.gz')))
 for k in cells:pretrain(k)
 with Pool(11,initializer=models) as p:writejob(p,D/'decide.gz',decide,enumerate(rows),512)
 put(D/'seal.json',{str(p):digest(p) for p in [*D.glob('*.gz'),*D.glob('*/*.npz')]})
 with Pool(11) as p:writejob(p,D/'confirm.gz',scoring,[(r,False) for r in rows],512)
 from select538 import analyze
 result=analyze();put(D/'selection.json',result);stamp('selected',result['choice'])
