"""Secondary read: compare the actual use of a paid ticket with the use forgone, without imputing unpaid trials."""
from pathlib import Path
import numpy as np,json,sys
from collections import Counter,defaultdict
P=Path(__file__).resolve().parent
rd=lambda p:json.loads(p.read_bytes())
def main():
 mode,name=sys.argv[1:3];out=P/name;d=rd(out/'summary.json');fit=P/rd(out/'start.json')['train'];hist=P/('wire_archive1' if mode=='wire' else 'archive1');a=b=0.
 for root in (fit,hist):
  for f in root.glob('*.npz'):
   if f.stem=='freeze':continue
   with np.load(f,allow_pickle=False) as z:a+=z['old_xy'][0,1];b+=z['old_gram'][0,0]
 base=a/b;M=defaultdict(Counter);cross=defaultdict(Counter);roles=Counter()
 for dp in sorted((out/'capture').glob('*/*_blind')):
  for k in 'UT':
   rows=rd(dp/(k+'_cases.json'));hmap={r['rt']:r for r in rows}
   def mean(r,j):
    if j<0:return 0.
    return np.mean([t['y'][str(j)][1] for t in r['future']])
   for c in rows:
    if c.get('kind')!='payer':continue
    r=hmap[c['plan']['recipient']];idx=r['plan']['choice']['full'];p=c['plan']
    if idx<0:continue
    rt,j,dest=r['plan']['links'][idx];o=hmap[rt];ev=r['third']['y'][str(dest)];use=p['return_to']['full'] is not None;usepre=p['return_to']['pre'] is not None;new=p['donor_prepost']['full'];cost_hat=p['price'];s=c['s'];q=c['q'];k2=s if c['second_test']['y'][str(s)][1]+(s==q)*c['first_test']['y'][str(q)][1]>0 else -1
    cost=mean(c,c['final']['v411'])-mean(c,k2);t=c['returns'].get(str(rt),{}).get('y',{}).get(str(j));receipt_cat='negative' if ev[1]<0 else 'positive' if ev[1]>0 else 'neutral';paid='paid' if use else 'not_paid'
    for tag in ('all',paid,receipt_cat):
     z=M[tag];z.update(n=1,cost=cost,predicted_cost=cost_hat,current_benefited_from_third=int(cost>0),current_harmed_by_third=int(cost<0),allocated=int(use),pre_allocated=int(usepre))
    if t is None:
     assert not use and not usepre;M['uncharged_unobserved']['n']+=1;continue
    hit=int(t[1]>0);orig=hit*mean(o,j);du=orig-cost
    for tag in ('observable',paid,receipt_cat+('_paid' if use else '_unpaid')):
     m=cross[tag];m.update(n=1,origin=orig,local_price=cost,net=du,better=int(du>0),worse=int(du<0),same=int(du==0),pre_brier=(new[2]-hit)**2,post_brier=(new[3]-hit)**2,const_brier=(base-hit)**2)
    if use!=usepre:
     delta=du if use else -du;z=M[receipt_cat];z.update(redirect=1,feedback_net=delta,feedback_win=int(delta>0),feedback_loss=int(delta<0),feedback_tie=int(delta==0))
 z=cross['paid'];expected=d['arms']['full'];assert z['n']==expected.get('returned',0) and abs(z['net']-expected['delta_anchor']-expected['delta_payer'])<1e-8
 output=dict(scope='Only marginal results whose origin test really occurred are available. Unpaid but observed subset is selected, no extrapolation. Signs use eight held visits.',training_constant_probability=base,bids=M,actually_observable=cross)
 with (out/'ticket_value.json').open('x',encoding='utf8') as f:json.dump(output,f,ensure_ascii=False,indent=2)
 print(z)
if __name__=='__main__':main()
