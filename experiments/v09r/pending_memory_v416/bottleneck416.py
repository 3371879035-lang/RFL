from pathlib import Path
import json,gzip,sys
from collections import Counter
from summarize416 import AR,read,wr
P=Path(__file__).resolve().parent
def go(wire):
 ex=P/('wire_exam' if wire else 'exam1');res=read(ex/'findings.json');meta=read(ex/'audit.json');assert meta['complete']
 ids=read(ex/'start.json')['ids'];bins={a:Counter() for a in AR};diff=Counter();g={};evidence=Counter();J=Counter()
 for i in ids:
  for f in (ex/'capture'/str(i)).glob('window_*'):
   roots=read(f/'records.json');lock=read(f/'locks.json');birth={};h={a:{} for a in AR};order={a:[] for a in AR};seal=False;pending={}
   with gzip.open(f/'chronology.jsonl.gz','rt',encoding='utf8') as stream:
    for line in stream:
     if not line.startswith('["m",'):continue
     _,tag,*v=json.loads(line)
     if tag=='register':
      b,u=v;birth[u]=b
     elif tag=='grant':
      b,s,a,p,old,sh=v;assert not seal;order[a].append((b,s,p['uid'],p['side']));pending[a]=p
     elif tag=='receipt':
      b,s,a,u,key,reuse,y,after=v;assert pending[a]['uid']==u and not seal;h[a].setdefault(u,[]).append((pending[a]['side'],y[1],after,b));del pending[a]
     elif tag=='seal':seal=True
   assert seal and not pending and [x[:3] for x in order['balanced']]==[x[:3] for x in order['repeat']]
   for a,b in zip(order['learn'],order['book'],strict=True):
    assert a[:2]==b[:2];diff['allocated_slots']+=1;diff['case_diff']+=a[2]!=b[2];diff['case_or_side_diff']+=a[2:]!=b[2:]
   for u,b in birth.items():
    r=roots['rows'][u];pair=[r['f']['pre'],r['f']['other']];future=[sum(t['y'][str(j)][1] for t in roots['held'][u]) for j in pair];good={j for j,v in enumerate(future) if v>0};base_sum=[sum(r[n]['y'][str(r[v])][1] for n,v in [('one','q'),('two','a'),('three','b')] if r[v]==j) for j in pair]
    diff['final_decision_different']+=lock[u]['learn']!=lock[u]['book']
    for a in AR:
     H=h[a].get(u,[]);K=(H[-1][2] if H else -1);assert lock[u][a]==(pair[K] if K>=0 else -1)
     if not good or K in good:continue
     if b==7:why='born_last'
     elif not H:why='no_ticket'
     elif not any(s in good for s,_,_,_ in H):why='other_candidate'
     elif not any(s in good and v>0 for s,v,_,_ in H):why='tested_no_positive_revisit'
     else:why='positive_but_not_retained'
     bins[a][why]+=1
    for s,v,_,_ in h['learn'].get(u,[]):
     J['tickets']+=1;J['good_side']+=s in good;J['bad_side']+=future[s]<0;J['zero_side']+=future[s]==0
     if v>0:evidence['positive_actual']+=1;evidence['positive_actual_good_future']+=future[s]>0;evidence['positive_actual_bad_future']+=future[s]<0;evidence['positive_actual_zero_future']+=future[s]==0
 for a in AR:assert sum(bins[a].values())==res['blind']['arms'][a]['missed_good']
 assert J['tickets']==res['blind']['arms']['learn']['tickets'];wr(ex/'bottlenecks.json',dict(missed=bins,full_vs_booking=diff,full_paid_opportunities=J,positive_receipts=evidence,balanced_same_case_order=True))
if __name__=='__main__':go(len(sys.argv)>1 and sys.argv[1]=='wire')

