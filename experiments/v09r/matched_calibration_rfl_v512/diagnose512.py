"""Descriptive arithmetic on frozen predictions and outcomes only. No fitting/actions."""
from audit512 import *
from collections import Counter
z=read('RESULTS.json')
assert z['decision']=='STOP_T'
scores=z['T']['coverage']
coef=np.load('early.post.npz')['r']
details={d['root']:d for d in scores['details']}
parts={k:Counter() for k in ['early','late','raw','all']}
splits={};miss=[];wits=[];cost=Counter();hits=Counter();events={}
deltas=[];per_arm={};matrix={};slots=[]
for h,p in zip(raw('T.cover'),raw('T.cgrade'),strict=True):
 if not p:continue
 t=h['terminal'];q=t['menu'];j=t['j'];i=t['pick'];g=details[h['r']]
 y=np.array([l['menu_bits'] for l in p])
 w=(y==3).sum(0)
 aa=w[0];u=w[j];assert aa==g['AO'][0] and w[i]==g['wins'][1]
 early=(coef[:,0]+coef[:,1:]@t['features']).mean()
 keep=dict(early=early>0,late=i!=0,raw=t['raw_gain']>0,all=True)
 for key,k in keep.items():
  parts[key].update(n=int(k),gain=int(u-aa)*int(k),actual=int(aa+(u-aa)*k))
 y0=(y[:,0]==3);yj=(y[:,j]==3)
 gain=int(u-aa)
 tag='raw%d_final%d'%(keep['raw'],keep['late'])
 action=q[j];kind='O' if not action else ('AB' if len(action)==2 else 'B')
 for group in [tag,'type_'+kind,'adopt_%s_%s'%(int(bool(i)),kind),'move_'+str([(x[0],x[-1]) for x in action])+'_accept'+str(int(bool(i)))]:
  events.setdefault(group,Counter()).update(n=1,net=gain,rescue=int((yj&~y0).sum()),harm=int((~yj&y0).sum()))
 if i:cost.update(str(int(b)) for b in y[y0&~yj,j])
 for name,k in [('s','accessible'),('d','sinfo')]:
  oth=t[k];jj=oth['j'];ii=oth['pick']
  assert w[ii]==g['accessibleY' if name=='s' else 'swins']
  per_arm.setdefault(name,Counter()).update(accept=int(ii!=0),nom_wins=int(w[jj]),wins=int(w[ii]),gap=int(w[i]-w[ii]),nom_diff=int(u-w[jj]),same_nom=int(j==jj))
  v='same' if i==ii else 'both_change' if i and ii else 'r_only' if i else 'other_only'
  splits.setdefault(name,{}).setdefault(v,Counter()).update(n=1,gap=int(w[i]-w[ii]),same_nom=int(j==jj))
 a=t['ordinary'];idx=a['pick'];idx2=t['accessible']['pick']
 tag='missing' if a['menu'][idx] not in q else 'available'
 matrix.setdefault(tag,Counter()).update(n=1,effect=int(g['ordinaryY']-w[idx2]),overfull=int(g['ordinaryY']-w[i]))
 pos=[k for k,z in enumerate(p) if j>=3 and j%2 and h['coverage'][j//2-1] in z['wins'].get(0,[])]
 if pos:
  (wits if i else miss).append(dict(root=h['r'],gain=gain,first=sum(k<16 for k in pos),second=sum(k>=16 for k in pos),pred=t['delta']*32))
 slots.append(int(g['ordinaryY']-w[idx2]))
 deltas.append([gain*(int(bool(i))-int(keep[k]))/32 for k in ['raw','early','all']])
adv=np.array([[sum(b['loss'] for b in a['blocks']) for a in g] for g in raw('T.plan')])
d=adv[:,1]-adv[:,0]
out=dict(hash=sha('RESULTS.json'),counterfactual=parts,effects={k:ci(np.array(deltas)[:,j]) for j,k in enumerate(['raw','early','all'])},events=events,break_bits=cost,nomination=per_arm,split=splits,coverage=matrix,coverage_effect=ci(np.array(slots)/32),strict_kept=wits,strict_rejected=miss,flow_wtl=[sum(d>0),sum(d==0),sum(d<0)])
save('diagnosis.json',out)
print(json.dumps({k:v for k,v in out.items() if k!='events'},default=lambda x:x.tolist()))
print({k:v for k,v in events.items() if k.startswith(('raw','adopt'))})
