"""Post-result descriptive question: what actually happened on second tickets after provisional acceptance? No new native run."""
from pathlib import Path
from collections import Counter
import json,gzip
from summarize416 import read,wr
P=Path(__file__).resolve().parent
def run():
 ex=P/'exam1';cc=Counter();by={k:Counter() for k in ('first','second_on_original','second_on_kept')};prom_goals=Counter()
 for d in (ex/'capture').glob('*/window_*'):
  r=read(d/'records.json');lk=read(d/'locks.json');m={};old={}
  with gzip.open(d/'chronology.jsonl.gz','rt',encoding='utf8') as f:
   for line in f:
    if not line.startswith('["m",'):continue
    _,tag,*v=json.loads(line)
    if tag!='receipt' or v[2]!='learn':continue
    b,s,arm,u,key,_,y,new=v;dep,side=map(int,key.split(':'));h=m.setdefault(u,[]);prev=h[-1][3] if h else -1;assert dep==len(h)
    nm='first' if not h else 'second_on_kept' if prev>=0 else 'second_on_original';t=by[nm];t.update(tickets=1,positive=y[1]>0,negative=y[1]<0,zero=y[1]==0,local_only=y[0]==3 and y[1:3]==[0,0],new_positive=prev<0<=new,new_negative=prev>=0 and new==-1,switch=prev>=0 and new>=0 and prev!=new)
    if dep==1 and prev>=0:t.update(same=side==prev,other=side!=prev,same_received_negative=side==prev and y[1]<0,other_received_positive=side!=prev and y[1]>0)
    h.append((b,side,int(y[1]),new))
  for u,h in m.items():
   root=r['rows'][u];pair=[root['f']['pre'],root['f']['other']];val=[sum(t['y'][str(j)][1] for t in r['held'][u])/8 for j in pair];first=h[0];K=first[3]
   if K>=0:
    cc.update(kept_after_first=1,kept_only_on_last_batch=first[0]==7,kept_could_be_rechecked=first[0]<7,second_after_first_kept=len(h)==2,negative_future=val[K]<0,neg_future_could_recheck=val[K]<0 and first[0]<7,neg_future_did_recheck=val[K]<0 and len(h)==2)
   last=h[-1][3];goal=sum(t['y'][str(pair[last])][2] for t in r['held'][u])/8 if last>=0 else 0
   if last>=0:prom_goals.update(goal_up=goal>0,goal_down=goal<0,goal_flat=goal==0)
 wr(ex/'reconsideration.json',dict(tickets=by,first_promotions=cc,goals_for_new_keeps=prom_goals));print(by,cc,prom_goals)
if __name__=='__main__':run()

