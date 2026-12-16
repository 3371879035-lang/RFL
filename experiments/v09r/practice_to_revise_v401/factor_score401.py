from pathlib import Path
from collections import Counter,defaultdict
import json,gzip,sys
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def util(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
def sumstat(v):return dict(n=len(v),net=sum(v),help=sum(t>0 for t in v),hurt=sum(t<0 for t in v),tie=sum(t==0 for t in v))
def main():
 r=P/'factor_run1';ex=j(r/'exit.json');assert ex['complete'];out=[];T=Counter()
 for p in sorted(r.glob('[0-7]/*_blind/factor.json')):
  i=int(p.parent.parent.name);D=j(p);seen={};meter=Counter()
  for s in gzip.open(p.parent/'raw.jsonl.gz','rt',encoding='utf8'):
   y=json.loads(s);kind,k,h,rt=y[:4];key=k,h,rt
   if kind=='locked':assert key not in seen;seen[key]=dict(g=y[4],early=y[5:7],parent=y[7],arms={})
   elif kind=='reference':
    z=y[4];assert z[0]=='finished' and z[2]==k and z[4]==rt;seen[key]['ref']=z[7];meter.update(episodes=1,steps=len(z[8]))
   elif kind=='end':
    sid,e,bit,tr,sub,ac,card=y[4:];u=seen[key];assert len(tr)==len(sub) and sub[4]==e==u['early'][int(sid[0])] and all(t[0][0]==j0 for j0,t in enumerate(tr));meter.update(episodes=1,steps=len(tr))
    if sid[1]=='0':assert ac is None and not card
    for t in range(5,len(tr)):assert sub[t]==(ac[1] if ac and ac[0]==t else tr[t][1])
    u['arms'][sid]=(util(u['ref'],bit,u['g']),ac,tr,bit)
  assert meter==Counter(j(p.parent/'cost.json')['native']);T.update(meter)
  for k in 'UT':
   for v in D[k]:
    u=seen[k,v['h'],v['rt']];Z=u['arms'];assert set(Z)=={'00','01','10','11'} and v['Y']=={a:t[0] for a,t in Z.items()} and v['late']=={a:t[1] for a,t in Z.items()} and v['e']==u['early'];assert Z['00'][2][:4]==Z['10'][2][:4] and Z['00'][2][4][:2]==Z['10'][2][4][:2]
    for pre in '01':assert Z[pre+'0'][2][:5]==Z[pre+'1'][2][:5]
    a,b,c,d=(Z[x][0] for x in ('00','10','01','11'))
    if u['early'][0]==u['early'][1]:assert Z['00']==Z['10'] and Z['01']==Z['11']
    out.append(dict(source=i,track=k,root=v['rt'],e=u['early'],g=u['g'],Y=v['Y'],late=v['late'],bits={x:y[3] for x,y in Z.items()},early_if_ordinary=b-a,early_if_reactive=d-c,late_if_public=c-a,late_if_learnt=d-b,interaction=d-b-c+a,net=d-a,early_phys=Z['00'][2]!=Z['10'][2],late_phys0=Z['00'][2]!=Z['01'][2],late_phys1=Z['10'][2]!=Z['11'][2]))
 assert T==Counter(ex['cost']);G={}
 for label in ['all','U','T',*map(str,range(8))]:
  z=[x for x in out if label in ('all',x['track'],str(x['source']))];G[label]=dict(n=len(z),early_changed=sum(t['e'][0]!=t['e'][1] for t in z),early_phys=sum(t['early_phys'] for t in z),late_phys_under_public=sum(t['late_phys0'] for t in z),late_phys_under_learnt=sum(t['late_phys1'] for t in z),zero_to_sign_or_sign_changed=sum((t['late_if_public']>0)-(t['late_if_public']<0)!=(t['late_if_learnt']>0)-(t['late_if_learnt']<0) for t in z),nonzero_interaction=sum(t['interaction']!=0 for t in z),**{n:sumstat([t[n] for t in z]) for n in ['early_if_ordinary','early_if_reactive','late_if_public','late_if_learnt','interaction','net']})
 with (P/'factor_result.json').open('x',encoding='utf8') as f:json.dump(dict(groups=G,cost=T,examples=[z for z in out if z['interaction']!=0][:15]),f,separators=(',',':'))
 print(G['all'])
if __name__=='__main__':main()
