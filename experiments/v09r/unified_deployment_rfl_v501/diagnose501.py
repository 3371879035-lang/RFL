"""Read-only analysis of the already opened T panel. No new simulator calls."""
from audit501 import *
from collections import Counter
D=read("RESULTS.json");assert D['decision']=='STOP_T'
g=D['T']['coverage']['details']
rows={x['root']:x for x in g}
diag=[]
for h,score in zip(raw('T.cover'),raw('T.cgrade'),strict=True):
 if not score:continue
 j=h['terminal'];u=j['pick'];v=j['ref'];k=j['summary']
 x=rows[h['r']]
 l=[]
 for t,s in enumerate(score,701):
  z=s['wins'].get(0,[])
  l+= [h['coverage'].index(i)+1 for i in z if i in h['coverage']]
  y=[o['bit'] for o in s['decisions']['pick']]
  if t in x['hit_ids']:assert y[0]==0 and y[1] in (1,2) and y[2] in (1,2) and y[3]==3
 diag.append(dict(root=h['r'],same=u==v,eqsum=u==k,rank=u//2 if u>=3 and u%2 else 0,ref=v,chosen=u,summary=k,hit=x['hit_ids'],slots=sorted(set(l)),axis=x['axis'],cover=x['cover'],gain=x['wins'][1]-x['wins'][0],S=x['wins'][1]-x['swins'],prior=x['wins'][1]-x['AO'][0]))
def sub(rows):
 z=[x['gain'] for x in rows]
 return dict(n=len(z),total=sum(z),more=sum(w>0 for w in z),less=sum(w<0 for w in z),vs_A=sum(x['prior'] for x in rows),vs_sum=sum(x['S'] for x in rows),strict=sum(bool(x['hit']) for x in rows),hits=sum(len(x['hit']) for x in rows))
report={k:sub([x for x in diag if f(x)]) for k,f in {
 'all':lambda x:True,'different':lambda x:not x['same'],'diff_summary':lambda x:not x['eqsum'],'available':lambda x:x['cover'],'not_available':lambda x:not x['cover'],'first_hit':lambda x:1 in x['slots'],'first_only':lambda x:x['slots']==[1],'not_first':lambda x:x['cover'] and 1 not in x['slots'],'chosen_first':lambda x:x['rank']==1,'missed':lambda x:x['cover'] and not x['hit'],'discordant':lambda x:x['hit'] and not rows[x['root']]['ref']}.items()}
report.update(hits_by_slot=dict(Counter(str(x['rank']) for x in diag if x['hit'])),gain_ci=ci([x['gain']/32 for x in diag]),exclusive=[x for x in diag if x['hit'] and not rows[x['root']]['ref']])
flow=raw("T.plan")
report['stream_count']=dict(Counter(str(np.sign(sum(x['loss'] for x in b['blocks'])-sum(x['loss'] for x in a['blocks']))) for a,b in flow))
report['same_menu_root_changes']=dict(only_covered=sum(x['cover']>0 and x['base']==0 for x in g),only_independent=sum(x['cover']==0 and x['base']>0 for x in g))
print(json.dumps(report,default=lambda x:x.tolist()))
save('diagnosis.json',dict(summary=report,records=diag))
