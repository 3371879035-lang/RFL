"""Post-seal independent support and pair diagnostics, no policy imports."""
from audit542 import *
from collections import defaultdict,Counter
def support(out):
 counts={}; effects=defaultdict(list);raw=[]
 for arm in 'rsdx':
  d=defaultdict(list);v=Counter()
  for path in sorted(out.glob('extra?'+arm+'?.gz')):
   for row in gz(path):
    r,s,c,Q,final=row;d[r].append(c)
  for tags in d.values():v['+'.join(sorted('xABC'[s] for s in tags))]+=1
  for path in sorted(out.glob('?'+arm+'?.data.npz')):
   with np.load(path) as z:
    pairs=z['links'];y=z['y'];valid=z['mask'][:,:,0];cl=z['cls']
    edge=valid[:,:,None]&valid[:,None,:]&np.triu(np.ones((8,8),bool),1)[None]
    gap=np.rint(abs(y[:,:,0,None]-y[:,None,:,0])*12)
    v['pairs']+=int(edge.sum());v['diverged']+=int((edge&(pairs>0)).sum());v['nonzero_gap']+=int((edge&(gap>0)).sum())
    v['B_count']+=int((cl==2).sum())
    v['min_supported']+=int((edge&(cl==2)[:,None,None]&(gap>0)).sum())
  counts[arm]=v
 for a,b in zip(gz(out/'commit1.gz'),gz(out/'grade1.gz'),strict=True):
  if not all(sum(u)>=4 and sum(v)<=2 for u,v in b['evidence']):continue
  _,_,Q,_,p=a['changed'];op=b['options'];g=a['changed_nom']
  disc=np.array([sum(t['discover']) for t in op]);conf=np.array([sum(t['confirm']) for t in op])
  i=int(disc.argmax());q=Q.index(a['changed'][0])
  if len(Q)>1:
   scores=np.array([x*y*(2*z-1) for x,y,z in p]);scores[0]=0
   ix=np.triu_indices(len(Q),1)
   z=(conf/16-scores)
   for k in ['all','held' if a['r']%2==0 else 'familiar']:
    effects[k+'_diff_err'].append(np.mean((z[ix[0]]-z[ix[1]])**2))
   if i and i!=g:
    tag='positive_discovery_not_nominated'
    effects[tag+'_gap'].append(conf[i]-conf[g])
    effects[tag+'_pred'].append((scores[i]-scores[g])*16)
    effects[tag+'_base'].append(int(Q[i][:4]!=Q[0][:4]))
  raw.append(dict(root=a['r'],discovery=i,nom=g,chosen=q,discover=disc.tolist(),confirm=conf.tolist(),nom_minus_discovery=int(conf[g]-conf[i])))
 return dict(training=counts,metrics={k:ci(v) for k,v in effects.items()},strict=raw)
if __name__=='__main__':
 with open('support.json','x') as f:json.dump({s:support(Path(s)) for s in ('dev','formal') if Path(s).is_dir()},f,indent=1)
