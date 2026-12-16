"""Post STOP only. Freeze k=1 and all training menus. Compare C on/off in k=2, raw decisions only."""
from train545 import *
from audit545 import gz,ci
import shutil
src=Path("dev");out=Path("post_rank")
def fork(j):
 for k in range(3):shutil.copyfile(src/f'{j}r{k}.data.npz',out/f'{j}r{k}.data.npz')
 shutil.copyfile(src/f'{j}r1.npz',out/f'{j}r1.npz')
 return fit((out,j,2,'r',DEV,'1010'))
def initialize():
 global old,new,cfg
 old=[weights(src/f'{j}r2.npz') for j in range(3)]
 new=[weights(out/f'{j}r2.npz') for j in range(3)]
 cfg=rd(src/'calibration.json')['r']
def one(inp):
 j,a,b=inp;r=a['r'];c=W.context(r)
 record={'root':r,'familiar':r%2}
 if j==0:
  if 'a' not in a:return record
  o=tuple(a['o'][0]);q=tuple(a['a'][0]);h=[packet(o,play(c,0,o),0),packet(q,play(c,1,q),0)]
  if 'unseen' in a:
   Q=list(map(tuple,a['unseen']));tr=np.array(b['Y']).sum(1)
   for t,w in enumerate([old,new]):
    p=predict(w,'r',h,Q,0)[:,0];pre=predict(w,'r',h[:1],Q,0)[:,0]
    if not t:assert np.allclose(p,a['p']['full'],atol=1.e-6) and np.allclose(pre,a['p']['pre'],atol=1.e-6)
    record['top'+str(t)]=int(tr[p.argmax()]);record['uplift'+str(t)]=int(tr[p.argmax()]-tr[pre.argmax()])
  if not state(h)[1] or 'challenge' not in a:return record
  Q=list(map(tuple,a['menu']));y0=sum(v[2] for v in b['a'])
  for t,w in enumerate([old,new]):
   pm=predict(w,'r',h,Q,0);k=int(nomination(pm,True));raw=valueof(pm,'r')[k]
   if not t:assert k==a['challenge']['j']
   # challenger not scored in original dev? post-stop replay SAME tapes, never substituted into primary.
   val=sum(W.roll(c,1000000+u,Q[k])['y'][2] for u in range(24))-y0
   if not t:assert val==sum(b['challenge'])-y0
   record['local_nom'+str(t)]=val;record['local_raw'+str(t)]=val*int(raw>0)
 else:
  if not all(sum(x)>=4 and sum(z)<=2 for x,z in b['evidence']):return record
  M,q,_,_=block(c,0,W.incumbent(c),[],0,'r',(old,cfg))
  assert q==tuple(a['old'])
  h=(M+[packet(q,play(W.context(r,0,1),60000,q),1)])[-L:]
  Q=list(map(tuple,a['changed'][2]));G=[sum(x['confirm']) for x in b['options']]
  record['prior']=a['changed_invalid'][1]
  for t,w in enumerate([old,new]):
   pm=predict(w,'r',h,Q,1);k=int(nomination(pm,True)) if len(Q)>1 else 0
   if not t:assert k==a['changed_nom']
   record['third_nom'+str(t)]=G[k]-G[0]
   record['third_raw'+str(t)]=(G[k]-G[0])*int(valueof(pm,'r')[k]>0)
 return record
if __name__=='__main__':
 out.mkdir()
 with Pool(3) as p:put(out/'fits.json',list(p.map(fork,range(3))))
 with Pool(9,initializer=initialize) as p:
  rows=list(p.map(one,[(j,a,b) for j in (0,1) for a,b in zip(gz(src/f'commit{j}.gz'),gz(src/f'grade{j}.gz'),strict=True)],chunksize=5))
 put(out/'ledger.json',rows);summary={}
 for key in ['top','uplift','local_nom','local_raw','third_nom','third_raw']:
  for group in ['all','held','familiar']+(['prior'] if 'third' in key else []):
   q=np.array([[z[key+'0'],z[key+'1']] for z in rows if key+'0' in z and {'all':True,'held':not z['familiar'],'familiar':z['familiar'],'prior':z.get('prior')}[group]])
   summary[key+'_'+group]=dict(totals=q.sum(0).tolist(),delta=ci(q[:,1]-q[:,0]))
   print(key,group,len(q),q.sum(0))
 put(out/'summary.json',summary)
