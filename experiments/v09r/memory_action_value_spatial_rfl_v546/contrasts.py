"""Descriptive intervention on sealed menus. Never selects a checkpoint or changes a decision."""
from audit546 import *
from exclusive import project
from collections import defaultdict

def analysis(path):
 model=read(path/'rank.json')['r']['model']
 rows=[]
 for j in (0,1):
  for a,b in zip(gz(path/f'commit{j}.gz'),gz(path/f'grade{j}.gz'),strict=True):
   if not j:
    if a.get('challenge',{}).get('key')!='local1':continue
    Y=np.array(b['hold_menu'])
    z=a['rank_features'];group='hold';M=O=None
    disc=None;live=a['menu'].index(a['q']);nom=a['challenge']['j']
   else:
    if not all(sum(v)>=4 and sum(u)<=2 for v,u in b['evidence']):continue
    prior=a['changed_invalid'][1]
    group='prior' if prior else 'other'
    Y=np.array([v['confirm'] for v in b['options']])
    z=a['changed_features'];info=a.get('changed_mem',dict(M=0,O=0))
    M,O=info['M'],info['O'];disc=int(np.argmax([sum(v['discover']) for v in b['options']]))
    live=a['changed'][2].index(a['changed'][0]);nom=a['changed_nom']
   z=list(map(np.array,z));p=z[0][:,1:16]
   g,anchor,heads=project(p,z,model,True)
   raw=(1-p[0,0])*p[:,6]-p[0,0]*p[:,12];raw[0]=0
   metrics={};picks={}
   for name,vec in [('raw',raw),('anchor',np.r_[0,anchor]),('xor',g)]:
    idx=int(vec[1:].argmax()+1) if len(g)>1 else 0
    picks[name]=idx
    picks[name+'_accept']=idx if vec[idx]>0 else 0
    metrics[name+'_pred']=float(vec[idx]*Y.shape[1])
   picks.update(nom=nom,live=live)
   if j:picks.update(M=M,O=O,disc=disc)
   gains=Y.sum(1)-Y[0].sum()
   metrics['zero_menu']=float(not gains.any())
   metrics['max_in_sample']=int(gains.max())
   for name,ix in picks.items():
    metrics[name]=int(gains[ix])
    metrics[name+'_rescue']=int((Y[ix]>Y[0]).sum())
    metrics[name+'_break']=int((Y[ix]<Y[0]).sum())
   for name in ('raw','xor','nom'):
    ix=picks[name]
    metrics[name+'_raw_flip']=float(((1-p[0,0])*p[ix,6]+p[0,0]*p[ix,12])*Y.shape[1]) if ix else 0.
    metrics[name+'_xor_flip']=float(heads[0][0][ix-1]*Y.shape[1]) if ix else 0.
    metrics[name+'_xor_joint']=float(-heads[0][2][ix-1]*Y.shape[1]) if ix else 0.
   metrics['changed_nom']=int(picks['raw']!=picks['xor'])
   metrics['xor_minus_raw']=metrics['xor']-metrics['raw']
   if j:
    metrics['M_minus_O']=int(gains[M]-gains[O])
    metrics['live_minus_O']=int(gains[live]-gains[O])
    metrics['different']=int(M!=O)
   rows.append(dict(root=a['r'],kind=group,picks=picks,values=metrics))
 groups={}
 for g in ('hold','prior','strict'):
  r=[x for x in rows if (x['kind']!='hold' if g=='strict' else x['kind']==g)]
  for typ,rr in [('all',r),('seen',[x for x in r if x['root']%2]),('held',[x for x in r if x['root']%2==0])]:
   if not rr:continue
   def summary(t):
    return {k:ci([x['values'][k] for x in t]) for k in rr[0]['values']}
   groups[g+'_'+typ]=summary(rr)
   for mode in ['raw','xor']:
    q=sorted(rr,key=lambda x:x['values'][mode+'_pred'])
    groups[g+'_'+typ+'_'+mode+'_Q4']=summary(q[-(len(q)//4):])
 return dict(groups=groups,records=rows)
if __name__=='__main__':
 Path('contrast.json').write_text(json.dumps({a:analysis(Path(a)) for a in ['dev','formal'] if Path(a).exists()},allow_nan=False))
