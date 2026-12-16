"""Secondary analysis of sealed data. No reranking of submissions."""
from audit538 import *
correct={r['r']:r for r in read('actual_context538.json')}
from collections import defaultdict
def analyze(path):
 vals=defaultdict(lambda:defaultdict(list))
 def add(key,val):
  for k in keys:vals[k][key].append(float(val))
 for row,g in zip(gz(path/'commit1.gz'),gz(path/'grade1.gz'),strict=True):
  old=row['old'];q,receipt,Q,logs,heads=row['changed']
  heads=correct[row['r']]['triplet']
  ops=g['options'];assert old==Q[0]
  mm='held' if row['r']%2==0 else 'familiar'
  expired=all(sum(a)>=4 and sum(b)<=2 for a,b in g['evidence'])
  keys=['all',mm]+(['expired',mm+'_expired'] if expired else ['rest'])
  d,c=[np.array([sum(v[s]) for v in ops]) for s in ('discover','confirm')]
  x=d-d[0];y=c-c[0];t=int(x.argmax());v=Q.index(q)
  scores=np.array([a*b*(2*z-1) for a,b,z in heads]);j=1+int(scores[1:].argmax()) if len(Q)>1 else 0
  j=correct[row['r']]['nom'];assert v==0 or v==j
  add('rebuild',sum(p[:4]!=old[:4] for p in Q));add('n',len(Q))
  add('old',c[0]);add('oracle',max(y));add('max_discovery',max(x))
  add('both',np.any((x>0)&(y>0)));add('possible',max(y)>0);add('all_zero',max(c)==0)
  add('opportunity_missed',(max(y)>0 and y[j]<=0));add('lost_to_rejection',y[j]>0 and v==0)
  add('helped_by_rejection',y[j]<0 and v==0);add('reject_delta',y[v]-y[j])
  for tag,i in [('disc',t),('nom',j),('final',v)]:
   a=ops[i];diff=np.array(a['confirm'])-ops[0]['confirm'];D=sum(a['D']);C=abs(diff).sum();U=(diff>0).sum()
   add(tag+'_changed',i!=0);add(tag+'_base',Q[i][:4]!=old[:4]);add(tag+'_benefit',y[i]>0);add(tag+'_gain',y[i])
   add(tag+'_D',D);add(tag+'_C',C);add(tag+'_U',U)
 for a,b in zip(gz(path/'commit0.gz'),gz(path/'grade0.gz'),strict=True):
  if 'p' not in a:continue
  mm='held' if a['r']%2==0 else 'familiar'
  keys=['mechanism','mechanism_'+mm]
  truth=np.array(b['Y']).sum(1);pr=a['p']
  direct=np.argmax(a['direct']);product=np.argmax([d*c*(2*u-1) for d,c,u in a['unseen_triplet']])
  add('product_vs_direct',truth[product]-truth[direct]);add('different',direct!=product)
  for key,p in pr.items():
   add(key,truth[np.argmax(p)]);add('full_vs_'+key,truth[np.argmax(pr['full'])]-truth[np.argmax(p)])
   add('full_vs_'+key+'_changed',np.argmax(pr['full'])!=np.argmax(p))
   shift=np.array(pr['full'])-p;shift-=shift.mean()
   add(key+'_align',2*np.mean(shift*(truth/24-p)));add(key+'_cost',np.mean(shift**2))
 return {g:{k:ci(v) for k,v in t.items()} for g,t in vals.items()}
if __name__=='__main__':
 ans=analyze(Path('dev'))
 fp=Path('funnel.json')
 assert not fp.exists() or not fp.stat().st_size
 fp.write_text(json.dumps({'dev':ans},indent=2))
