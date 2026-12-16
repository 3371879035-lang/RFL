"""After the locked T audit only. Descriptive, not used for a decision."""
from audit498 import raw,read,sha,save,ci
from collections import Counter
import numpy as np
def inspect():
 data=read('gateT.json')['report']
 out={}
 for idx,name in enumerate(('r','s')):
  h=data['bills'][name];streams=h['flows'];points=h['details']
  def receipts(w):
   n=len(w)
   if not n:return dict(n=0)
   pred=np.sum([x['quoted'] for x in w],0)
   curr=np.sum([x['current'] for x in w],0)
   follow=np.sum([x['carry'] for x in w],0)
   def abac(x):return [x[1]-x[0],x[2]-x[0]]
   return dict(n=n,later=np.mean([x['late'] for x in w]),est=[pred[0]-pred[1],pred[0]],block=abac(curr),carry=abac(follow),net=abac(curr+follow))
  allchoices=sum((Counter(s['actions']) for s in streams),Counter())
  out[name]=dict(choices=dict(allchoices),all=receipts(points),same=receipts([p for p in points if p['same']]),different=receipts([p for p in points if not p['same']]),combo=receipts([p for p in points if p['combo']]),switch=[receipts([p for p in points if p['r']%2==i]) for i in range(2)])
 plans=raw('T.plan')
 def bill(b):
  return [sum(t['loss'] for t in b),sum(t['loss'] for t in b[:2]),sum(1 for t in b for q,v,p in t['log'] if p and v['bit'] not in (None,3)),sum(len(v['request']) for t in b for q,v,p in t['log'] if p)]
 totals=np.array([[bill(x['blocks']) for x in g]+[bill(x['free']) for x in g] for g in plans])
 out['order']='RFL Strong RFL_direct Strong_direct × losses first_quarter paid_losses paid_steps'
 out['bills']=totals.sum(0)
 for k,v in [('225',totals[::2]),('400',totals[1::2])]:
  out[k]=dict(bills=v.sum(0),vs_strong=ci(v[:,1,0]-v[:,0,0]),vs_direct=ci(v[:,2,0]-v[:,0,0]))
 rows=data['coverage']['details']
 out['terminal']=dict(wins=np.sum([x['wins'] for x in rows],axis=0),strict=[(x['root'],x['hit_ids']) for x in rows if x['pick']])
 for key in ('ref','pick'):
  out['terminal'][key]=dict(selected_AB=sum(t[key+'_AB'] for t in rows),exit=sum(t['cover']>0 and not t[key+'_AB'] for t in rows),order_loss=sum(t['cover']>0 and t[key+'_AB'] and not t[key] for t in rows))
 out['new_vs_old']={tag:sum(int(f(t)) for t in rows) for tag,f in [('new_only',lambda t:t['cover'] and not t['legacy']),('old_only',lambda t:t['legacy'] and not t['cover']),('equal_sets_of_opportunities_by_count',lambda t:t['legacy']==t['cover'])]}
 save('diagnosis.json',out)
if __name__=='__main__':inspect()
