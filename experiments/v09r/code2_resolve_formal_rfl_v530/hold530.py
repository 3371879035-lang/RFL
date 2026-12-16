"""Post-stop paired transitions of the already opened T panel; no new tapes."""
from stats528 import *
from collections import Counter
assert read('dev/RESULTS.json')['decision']=='STOP_T'
cases=raw('dev/T.cover');g=raw('dev/T.cgrade')
G={}
for a,v in zip(cases,g,strict=True):
 if not v:continue
 t=a['terminal'];m=t['menu'];j=t['j'];s=t['accessible'];h=a['receipt']['bit']
 assert s['menu']==m
 y=np.array([z['menu_bits'] for z in v]);b=y[:,0]
 assert y.shape==(32,16)
 flags=['all','code'+str(h),'accept' if t['pick'] else 'reject','agree_nom' if j==s['j'] else 'disagree_nom','strict' if any(z['wins'].get(0,[]) and t['pick'] in [3+2*a['coverage'].index(u) for u in z['wins'][0] if u in a['coverage']] for z in v) else 'other']
 for tag in flags:
  d=G.setdefault(tag,dict(n=0,roles=Counter(),anchor=0,predicted=0,nom_score=0,nom_harm=0,nom_save=0,accepts=0,nets={},matrix={}))
  d['n']+=1;d['anchor']+=int((b==3).sum())
  d['accepts']+=int(t['pick']>0)
  d['roles'][['O','B','AB'][len(m[j])]]+=1
  d['predicted']+=32*t['delta'];d['nom_score']+=32*t['raw_gain']
  for name,l in [('r',t['pick']),('s',s['pick']),('r_nom',j),('s_nom',s['j']),('r_raw',j if t['raw_gain']>0 else 0),('d',t['summary']),('ref',t['ref'])]:
   M=d['matrix'].setdefault(name,np.zeros((4,4),int))
   np.add.at(M,(b,y[:,l]),1)
   d['nets'].setdefault(name,[]).append(int((y[:,l]==3).sum()-(b==3).sum()))
for key,v in G.items():
 v['ci']={k:ci(np.array(w)/32) for k,w in v['nets'].items() if len(w)>1}
 v['nets']={k:sum(w) for k,w in v['nets'].items()}
 for k in ('nom_harm','nom_save'):v.pop(k)
 print(key,v['n'],v['roles'],v['accepts'],round(v['predicted'],2),v['nets'],v['matrix']['r'][3,:3],v['matrix']['r'][:3,3])
assert G['all']['nets']['r']==13 and G['all']['nets']['s']==67
save('hold.json',G)