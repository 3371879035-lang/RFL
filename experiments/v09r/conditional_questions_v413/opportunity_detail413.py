"""When both whole third alternatives really ran, can their actual receipts induce different retained actions? Never fill missing alternatives with zero."""
from common413 import *
from results413 import pay
def run(out,pol):
 st=Counter();m=Counter()
 for p in sorted((out/'capture').glob('*/*_blind/*_blocks.json')):
  k=p.name[0];rs=read(p.parent/(k+'_cases.json'))
  for b in read(p):
   n,j=b['target'];r=rs[n];t=r['third'];d=r['b0'];vals=t['y'];st['matched']+=1
   if str(j) not in vals or str(d) not in vals:st['missing_either']+=1;continue
   q,s=r['q'],r['s'];o=r['first_test']['y'][str(q)][1];v=r['second_test']['y'][str(s)][1]
   a0=samekeep(q,o,s,v,d,vals[str(d)][1]);a1=samekeep(q,o,s,v,j,vals[str(j)][1]);assert a0 in r['final'].values() and a1 in r['final'].values()
   y0=pay(r,a0);y1=pay(r,a1);w=y1-y0;a=r['last'][pol];actual=pay(r,r['final'][pol])
   if a0==a1:
    ju,du=pay(r,j),pay(r,d);neutral=vals[str(j)][1]==vals[str(d)][1]==0
    st.update(both_keep_original=(a0==-1),same_whole_two_neutral_receipts=neutral,same_whole_neutral_but_eight_positive=neutral and max(ju,du)>0,same_whole_neutral_but_eight_negative=neutral and min(ju,du)<0,same_whole_any_eight_alternative_better_than_kept=max(ju,du)>y0)
   st.update(both_paid=1,same_whole=a0==a1,different_whole=a0!=a1,different_held_utility=y1!=y0,different_whole_equal_held=a0!=a1 and y0==y1,challenger_better=w>0,challenger_worse=w<0,actor_ordered_challenger=a==j,actor_chose_better=w!=0 and actual==max(y0,y1),actor_chose_worse=w!=0 and actual==min(y0,y1))
 dump(out/'both_paid_detail.json',dict(actor=pol,selection='only exact targets with actual third-tape receipts for BOTH programs; selected by union of acting arms; not an upper bound for unevaluated tasks',counts=st));return st
if __name__=='__main__':print(run(P/'blind1','active'));print(run(P/'opportunity_cost_b'/'blind1','net'))
