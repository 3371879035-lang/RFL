from source424 import *
def job(arg):
 tag,i,dest=arg;src,cal,sm,tr=data_paths(tag);B,Yh=archive();M=oldactor(False);C=learned(False);R=loader(False);W=weights421(False);ow=matched()
 names=('x','mass0','hist','sg','m','F','Y','q','base','w','fund','inc','id','tr')
 sec={}; files={}
 for p,n,man,key in ((src,'data','audit','sha'),(cal,'cal','done','sha'),(sm,'s','done','sha'),(tr,'p','done','sha')):
  path=p/f'{n}_{i}.npz';bind=next(e for e in read(p/f'{man}.json')['workers'] if e['i']==i)[key];assert sha(path)==bind;files[n]=bind;sec[n]=dict(np.load(path))
 z,oc,ck,px=map(sec.get,('data','cal','s','p'));seenid=np.repeat(z['id'],3);assert np.array_equal(seenid,ck['id']) and np.array_equal(seenid,oc['id']) and np.array_equal(ck['base'],oc['base'])
 rr=[]
 for a in range(0,len(z['id']),128):
  sl=slice(a,a+128);pp=parents(M,C,R,W,B,z['root'][sl],z['px'][sl],z['stats'][sl],z['inc'][sl],z['first'][sl],z['receipt'][sl])
  for ii,p in enumerate(pp):
   h=a+ii;j=p['J'];order=[p['s'],1-p['s']];O=z['O'][h,6:12][:,order];bits=features(px['X'][h,6:12][:,order,:],B.features,B.cuts);cache={}
   for t in range(3):
    k=3*h+t;tok=int(z['O'][h,t,j]);x=px['X'][h,t,j];kk=(tok,x.tobytes())
    if kk not in cache:
     b=prep(B,Yh,p,tok,x,int(z['inc'][h]));cache[kk]=b
    b=cache[kk];np.testing.assert_array_equal(b['x'],ck['x'][k]);oh=forecast({nm:oc['mine_'+nm][k] for nm in ('p','mu','mv','m')},oc['A'][k],oc['X'][k],ow);q=query(oh,p['j'],b['base'])[0];F=np.stack([np.bincount(apply(bits[:,qq],b['rules'][qq]).astype(int)*8+O[:,qq],minlength=16).reshape(2,8)/6 for qq in (0,1)]);np.testing.assert_allclose(F@np.eye(5)[D],ck['F'][k].reshape(2,2,5),atol=6e-8);np.testing.assert_array_equal(ck['Y'][k],oc['Y'][k]);rr.append(prior_inputs(b,oh)+[F,ck['Y'][k],q,b['base'],z['window'][h],z['fund'][h],z['inc'][h],z['id'][h],z['track'][h]])
 path=dest/f'{tag}_{i}.npz';np.savez_compressed(path,**{k:np.asarray(v,dtype=np.int64 if k=='id' else np.int16 if k in ('q','base','w','fund','inc','tr') else np.float32) for k,v in zip(names,zip(*rr))});return dict(tag=tag,i=i,n=len(rr),sha=sha(path),inputs=files)
if __name__=='__main__':
 o=P24/'data1';o.mkdir();t=time.monotonic()
 with ProcessPoolExecutor(8) as pool:ws=list(pool.map(job,[(tag,i,o) for tag in ('new','old') for i in range(8)]))
 dump(o/'done.json',dict(complete=True,workers=ws,wall=time.monotonic()-t,source=sha(P24/'data424.py'),model=sha(P24/'MODEL.md'),plan=sha(P24/'PROTOCOL.md')));print(sum(w['n'] for w in ws),flush=True)
