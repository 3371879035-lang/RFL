from fit440 import load_all,weighting
from predict440 import *
def fold(root):return int.from_bytes(hashlib.blake2s(('440halves:'+str(int(root))).encode(),digest_size=4).digest(),'little')%2
def allpred(x,q,m,sc):
 return np.concatenate([members(x[i:i+200],q[i:i+200],m,sc) for i in range(0,len(x),200)])
def main():
 a=load_all();ids=a['id'];tr=np.array([not dev(i) for i in ids]);de=~tr;ii=np.flatnonzero(de);x=a['x'][de];q=a['q'][de];yy=a['y'][de];ds=ids[de];choose=np.array([fold(i)==0 for i in ds]);cal=~choose;wc=weighting(ds[choose]);wk=weighting(ds[cal]);o=W/'fit';lock=rd(o/'lock.json')
 with np.load(o/'scale.npz') as f:sc=dict(f)
 ms=[];rows=[];both=[]
 for mem in lock['members']:
  vals=[];pr=[]
  for c in mem['curve']:
   if not c['steps']:continue
   path=o/c['name'];assert dig(path)==c['sha']
   with np.load(path) as ff:m=dict(ff)
   out=allpred(x,q,m,sc);er=float(np.average(((out[choose,:,-1]-yy[choose,:,-1])**2).mean(1),weights=wc));vals.append([er,c['mark'],c['name'],c['sha']]);pr.append(out)
  best=min(range(len(vals)),key=lambda i:(vals[i][0],vals[i][1]));rows.append(vals);ms.append(vals[best]);both.append(pr[best][cal].astype('f8'))
 oo=np.stack(both);f=np.stack([(oo[:,:,:,0]*(oo[:,:,:,1]-oo[:,:,:,2])).mean(0),oo[:,:,:,3].mean(0)],axis=-1);m=np.average(f,axis=0,weights=wk);mu=np.average(a['y'][tr,:,-1],axis=0,weights=weighting(ids[tr]))
 X=np.concatenate([np.zeros((len(wk),1,2)),f-m],axis=1);g=np.c_[np.zeros(len(wk)),yy[cal,:,-1]-mu];X-=X.mean(1,keepdims=True);g-=g.mean(1,keepdims=True);X*=np.sqrt(wk[:,None,None]);g*=np.sqrt(wk[:,None]);beta=np.linalg.lstsq(X.reshape(-1,2),g.ravel(),rcond=None)[0];assert len(set(ds[choose]).intersection(ds[cal]))==0
 z=dict(utc=time.time(),sources=[x[2] for x in ms],selected=ms,selection_table=rows,subselection_roots=len(set(ds[choose])),calibration_roots=len(set(ds[cal])),mu=mu.tolist(),center=m.tolist(),beta=beta.tolist(),rank=int(np.linalg.matrix_rank(X.reshape(-1,2))),fit_source=dig(o/'lock.json'),plan=dig(W/'CALIBRATION.md'),code=dig(Path(__file__)));wr(o/'calibration.json',z);print(enc([z['sources'],z['beta'],z['subselection_roots'],z['calibration_roots']]),flush=True)
if __name__=='__main__':main()

