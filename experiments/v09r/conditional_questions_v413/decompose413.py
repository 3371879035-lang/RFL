"""Decompose downstream target benefit from the execution cost on the probe jobs; no new environment interactions."""
from common413 import *
from actor413 import ARMS,category
from results413 import pay
def readout(out):
 sums={a:{role:Counter() for role in ('donor','offered','target','rest')} for a in ARMS};change=Counter();by_src=defaultdict(Counter);ex=[];wc=Counter()
 for i in read(out/'start.json')['ids']:
  for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
   for k in 'UT':
    cases=read(dp/(k+'_cases.json'));bs=read(dp/(k+'_blocks.json'));roles={}
    for B in bs:
     an,aj=B['anchor'];tn,tj=B['target'];roles[an]='donor';roles[tn]='target'
     for qn,qj in B['offers']:roles[qn]='offered'
     p=B['plan'];tr=cases[tn];cur=pay(tr,tr['final']['active']);old=pay(tr,tr['final']['no_read']);by_src[i].update(n=1,paid_changed=tr['last']['active']!=tr['last']['no_read'],target_net=cur-old)
     obs=B['obs']['active'];cat=category(obs);wc[str(cat)]+=1;pre=(p['dc']+p['dg'])/2;post=(1-B['w']['active'])*p['dg']+B['w']['active']*p['dc'];z={'class':cat,'w':B['w']['active'],'before_d':pre,'after_d':post}
     if tr['last']['active']!=tr['last']['no_read']:
      change.update(cases=1,entered=(tr['last']['active']==tj),left=(tr['last']['no_read']==tj),favored_edit_useful=pay(tr,tj)>0,favored_edit_harmful=pay(tr,tj)<0)
      if len(ex)<5:ex.append(dict(i=i,k=k,wave=dp.name,rt=tr['rt'],net=cur-old,**z))
    for n,r in enumerate(cases):
     if 'q' not in r:continue
     role=roles.get(n,'rest');base=pay(r,r['final']['v411'])
     for arm in ARMS:
      a=r['final'][arm];v=pay(r,a);sums[arm][role].update(n=1,total_delta=v,vs_v411=v-base,won=v>base,lost=v<base,same=v==base)
 m=read(out/'metrics.json')
 for arm in ARMS:assert abs(sum(x['vs_v411'] for x in sums[arm].values())-(m['flow'][arm]['delta']-m['flow']['v411']['delta']))<1e-10
 dump(out/'decomposition.json',dict(by_role=sums,active_vs_noread_changed=change,changed_examples=ex,by_source_target=by_src))
from collections import defaultdict
if __name__=='__main__':readout(P/sys.argv[1])

