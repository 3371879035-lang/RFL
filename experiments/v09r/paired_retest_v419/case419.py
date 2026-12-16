"""Native single-case reconstruction of a blocked revision, selected descriptively after the blind run."""
from audit419 import opening
from exam419 import *
def build(o):
 # First in stored order: originally unresolved, both questions lead to stop for every visible answer,
 # but the actually chosen paid candidate yields a positive response and is positive in both independent future halves.
 import json,gzip
 match=None;plus=0;positive32=0
 for wr in read(o/'audit.json')['workers']:
  with gzip.open(o/'stored'/f"{wr['i']}.json.gz",'rt',encoding='utf8') as f:rs=json.load(f)
  for r in rs:
   if r['inc'] or any(a!=r['stop'] for q in r['route'] for a in q):continue
   ss=r['picks']['pair'];j=1+ss;half=np.array(r['Yhalf'])/16
   if r['obs'][0][ss]<6:continue
   plus+=1;positive32+=int(half[:,j].mean()>half[:,r['stop']].mean())
   if match is None and np.all(half[:,j]>half[:,r['stop']]):match=r
 if match is None:print('no exact example');return
 r=match;i,k,w,u=[r[j] for j in ('i','k','w','u')];o2=o/'capture'/str(i)/f'window_{w}_{k}';M=oldactor(False);_,_,dd,_,cs,*_=opening(o2,i,k,w,False,'blind',base_net(),M);x=cs[u];raw=dd['rows'][u];s=x['s'];q=r['picks']['pair'];s2=s if not q else 1-s;obs=r['obs'][0][q];hs=[[],[(s,x['o'])],[(s,x['o']),(s2,obs)]];series=[]
 for h in hs:
  v=M.view(x['bu'],0,h);series.append(dict(candidate_values=v['v'][0].tolist(),estimated_positive_next_for_chosen=float(v['M'][0,s2,6:].sum()),retained_native_side=int(v['old'][0])))
 native=[dict(tape=t,program=c['tar'][side],terminal_utility_delta=rec(a,c['tar'][side])[1],visible_symbol=token(a,c['tar'][side])) for t,c,side,a in [(3,x,s,raw['common19']),(4,x,s2,raw['second19'][0])]]
 result=dict(selection='descriptive after evaluation; not chosen to train or adopt a rule',i=i,k=k,w=w,u=u,id=r['root'],tar=x['tar'],paid=native,forecasts=series,canonical_presecond_routes=r['route'],future_halves=r['Yhalf'],positive_paid_receipts_among_open_null=plus,chosen_candidate_positive_over_32_after_such_receipt=positive32)
 dump(o/'example_blocked_revision.json',result);print(encode_json(result))
if __name__=='__main__':build(P19/'exam1')

