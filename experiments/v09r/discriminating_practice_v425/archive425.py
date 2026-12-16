from source425 import *
def fold(ids,mod=2):
 x=np.asarray(ids,dtype=np.uint64);x=x^(x>>np.uint64(30));x=x*np.uint64(0xbf58476d1ce4e5b9);x=x^(x>>np.uint64(27));x=x*np.uint64(0x94d049bb133111eb);return ((x^(x>>np.uint64(31)))%np.uint64(mod)).astype(int)
def loadpart(src,tr,i):
 meta=read(tr/'done.json')['workers'][i];p=src/f'data_{i}.npz';h=tr/f'p_{i}.npz';assert meta['i']==i and sha(p)==meta['oldsha'] and sha(h)==meta['sha']
 with np.load(p) as z,np.load(h) as t:return dict(z),t['X']
def embed(B,r,px,st,first,rec,inc):return ((key_input(r,px,st,first,rec,inc)-B.m)/B.sc)@B.PCA
def canonical(z,x):
 a=z['first'].astype(int);ix=np.stack((a,1-a),axis=1);return (np.take_along_axis(z['O'],ix[:,None,:],axis=2).astype('uint8'),np.take_along_axis(z['Y'],ix[:,None,:],axis=2),np.take_along_axis(x,ix[:,None,:,None],axis=2))
def reads(B,src,tr):
 out=[]
 for i in range(8):
  z,x=loadpart(src,tr,i);O,Y,X=canonical(z,x);E=embed(B,z['root'],z['px'],z['stats'],z['first'],z['receipt'],z['inc']);out.append((E,z['id'],O,Y,X))
 return tuple(np.concatenate(s) for s in zip(*out))
def discover(B,E,ids,Y,X):
 # All appearances of a numeric root share the discovery fold; one case per root.
 _,idx=np.unique(ids,return_index=True);E,Y,X=E[idx],Y[idx],X[idx];F=fold(ids[idx],4);E=np.column_stack((np.ones(len(E)),E));half=np.stack((Y[:,:12].mean(1),Y[:,12:].mean(1)),1);res=half.copy()
 for j in range(4):
  a,b=F!=j,F==j;ww=np.linalg.solve(E[a].T@E[a]+np.eye(E.shape[1])*4,E[a].T@half[a].reshape(a.sum(),4));res[b]-=(E[b]@ww).reshape(-1,2,2)
 out=[]
 for q in (0,1):
  for j in (0,1):
   f1=features(X[:,:4,j],B.features,B.cuts).sum(1);f2=features(X[:,4:8,j],B.features,B.cuts).sum(1);best=None
   for h in (1,2,3,4):
    aa,bb=f1>=h,f2>=h;p=aa.mean(0);r=bb.mean(0);den=p*(1-p);rep=np.maximum(0,(aa*bb).mean(0)-p*r)/np.sqrt(np.maximum(1e-9,den*r*(1-r)));co=aa.T@res[:,:,q]/len(aa)-p[:,None]*res[:,:,q].mean(0);score=(co[:,0]*co[:,1])/np.maximum(1e-9,den)*rep;ix=int(np.argmax(score));cand=(float(score[ix]),ix,h,float(p[ix]),float(rep[ix]))
    if best is None or cand[0]>best[0]:best=cand
   score,idxf,h,p,r=best;out.append(dict(target=q,descriptor_arm=j,index=idxf,field=int(B.features[idxf]),name=FN[int(B.features[idxf])],cut=float(B.cuts[idxf]),at_least=h,score=score,A_high=p,A_repeat_correlation=r))
 return out
def main():
 o=P25/'library';o.mkdir();B,_=archive();E,ia,O,Y,X=reads(B,V21/'practice1',P22/'trace_archive');rules=discover(B,E,ia,Y,X);del E,O,Y,X
 E,ib,ob,y,x=reads(B,P22/'practice1',P22/'trace_new');assert not np.intersect1d(ia,ib).size;ids,ix=np.unique(ib,return_index=True);x=x[ix];ob=ob[ix];yy=y[ix].mean(1);hs=[];codes=[]
 for rule in rules:
  bit=x[...,rule['field']]>rule['cut'];hs.append(bit[:,:4,rule['descriptor_arm']].sum(1)>=rule['at_least']);codes.append((8*bit[:,8:12]+ob[:,8:12]).transpose(0,2,1).astype('uint8'))
 np.savez_compressed(o/'bank.npz',emb=E[ix],ids=ids,mid=ob[:,4:8].transpose(0,2,1),H=np.stack(hs,1),code=np.stack(codes,1),Y=yy,fold=fold(ids))
 dump(o/'library.json',dict(complete=True,sha=sha(o/'bank.npz'),discovery_rows=len(ia),discovery_roots=len(np.unique(ia)),B_rows=len(ib),B_roots=len(ids),A_B_numeric_overlap=0,B_folds=np.bincount(fold(ids)).tolist(),rules=rules,source=sha(P25/'archive425.py'),plan=sha(P25/'PROTOCOL.md')));print(rules,flush=True)
if __name__=='__main__':main()
