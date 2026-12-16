"""Bindings to the unmodified thermal simulator and previous factual learner. The learner itself is in scopes393."""
from pathlib import Path
import sys,os,json,gzip
H=Path(__file__).resolve().parent;P392=H.parent/'experience_transport_v392';sys.path.insert(0,str(P392))
from factlab392 import FActor,Study391,policy_load,policy_save,B,models,orient,extract,yscore,hashcode,livefeatures,PRE_NAMES,LIVE_NAMES,arr,js,put,npz,K,torch,np,gziprows
from common392 import NAMES
from collections import Counter,defaultdict
METH=('inquire','uniform','practice')
BASIS=tuple(NAMES)+tuple(f'{m}_contrast{a}' for m in ('submitted','executed','joint') for a in range(4))+tuple(f'old_menu_contains_{a}' for a in range(4))+tuple(f'old_plan_requests_{a}' for a in range(4))
def load_f(i,k):
 return FActor(policy_load(P392/'fact1'/str(i)/'before_any_new_task.pt')[k])
def earlier(f,pre,u):
 ch,first,_=f.early_choice(pre[:,0],u)
 return ch,first,np.c_[pre[:,0],u,first,ch].astype(np.float32)
def view(f,X,g,inc,ch,first,slots):
 inc=np.maximum(0,inc);p=f.predict(X,g,inc);b=np.where((slots==first)&(ch==0),inc,p['late']);inside=(p['cmd'][:,:,None]==np.arange(4)).any(1);xx=np.c_[X,p['v'].reshape(len(X),12),inside,b[:,None]==np.arange(4)].astype(np.float32)
 # Public predictive distribution, MARGINAL over not-yet-observed reference terminal B, used only for ordinary episode prediction errors.
 marg=p['joint'][:,2].sum(2)
 return xx,b,inside,marg
def native_sample(st,k,s,ix):
 z=s[k];ab,_,pre=st.candidates(k,z);role,u=orient(z['ids'],pre,*models(st.i,k),st.i)
 return dict(ids=z['ids'][ix],g=z['g'][ix],ab=ab[ix],pre=pre[ix],role=role[ix],u=u[ix],ky=np.array(z['ky'],int)[ix],O=np.array(z['O'],int)[ix],Q=np.array(z['Q'],int)[ix],A=np.array(z['A'],int)[ix])
def glob(i):return {k:models(i,k) for k in K}
def subs(z,ix):return {k:v[ix] for k,v in z.items()}
def cat(rows):return {k:np.concatenate([s[k] for s in rows]) for k in rows[0]}
def write(stream,ob):stream.write(json.dumps(ob,separators=(',',':'))+'\n')
def incount(c,**kw):c.update({k:int(v) for k,v in kw.items()})
def filehash(p):
 import hashlib
 return hashlib.sha256(p.read_bytes()).hexdigest()
