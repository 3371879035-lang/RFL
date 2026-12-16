"""Descriptive accounting on the actions actually issued; no new trials or policy changes."""
from report417 import *
def work(wire):
 ex=P/('wire_exam' if wire else 'exam1');ans=read(ex/'findings.json');rows=[]
 for r in read(ex/'audit.json')['workers']:
  with gzip.open(ex/'stored'/f"{r['i']}.json.gz",'rt',encoding='utf8') as f:rows.extend(json.load(f))
 metrics={}
 for group in ('open','supported'):
  counts=Counter();separate={a:Counter() for a in ('local','masked','random','terminal')};event={}
  for x in rows:
   if bool(x['inc'])!=(group=='supported') or 'local' not in x['trace']:continue
   b=x['base'];bb=val(x,b);t=x['trace']['local'];y=x['trace']['masked']
   if 'nominated' not in t:counts['odd_only_probe']+=1;continue
   counts['completed']+=1;l=x['targets'][t['nominated']];m=x['targets'][y['nominated']];rl=x['locks']['local'];rm=x['locks']['masked'];lc=val(x,l)-val(x,m);rc=val(x,rl)-val(x,rm)
   counts.update(confirmation_chose_better=lc>0,confirmation_chose_worse=lc<0,confirmation_equal=lc==0,same_nom_different_final=l==m and rl!=rm)
   if l!=m:
    counts.update(rerouted=1,routed_but_same_action=rl==rm,routed_to_better_candidate_but_equal_final=(lc>0 and rc==0),routed_to_worse_candidate_but_equal_final=(lc<0 and rc==0),routed_equal_candidate_but_different_final=lc==0 and rc!=0)
   ev=event.setdefault(t['event'],Counter());ev.update(n=1,reroute=l!=m,final_diff=rl!=rm,read_better=rc>0,read_worse=rc<0)
   for a,c in separate.items():
    p=x['trace'][a];j=x['targets'][p['nominated']];u=val(x,j)-bb;fin=x['locks'][a];c.update(whole_tested=1,nominated_whole_better_than_initial=u>0,nominated_whole_worse_than_initial=u<0,actually_left_nominated=fin==j,actually_left_baseline=fin==b,tested_better_not_adopted=u>0 and fin!=j,tested_worse_not_adopted=u<0 and fin!=j,tested_better_adopted=u>0 and fin==j,tested_worse_adopted=u<0 and fin==j)
    if x['inc']:
     neg=(p['probe']==b and p['receipt'][1]<0) or (j==b and p['confirmed'][1]<0)
     c.update(directly_retested_old=p['probe']==b or j==b,direct_negative_on_old=neg,negative_old_but_kept=neg and fin==b,negative_old_and_changed=neg and fin!=b)
  assert counts['same_nom_different_final']==0;metrics[group]=dict(paired=counts,actual_decision=separate,by_observed_event=event)
 write(ex/'funnel.json',metrics);print({k:v['paired'] for k,v in metrics.items()})
if __name__=='__main__':work(len(sys.argv)>1 and sys.argv[1]=='wire')

