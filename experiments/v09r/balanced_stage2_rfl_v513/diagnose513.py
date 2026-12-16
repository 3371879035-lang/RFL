"""Post-stop, descriptive accounting only. No learner, no re-scoring."""
from audit513 import *
from collections import Counter
def detail(kind,field,index,refs):
 p=raw(kind+'/x.menu');g=raw(kind+'/x.menu.grade')
 rows=[];events=[];hist=Counter()
 for i,(hs,gr) in enumerate(zip(p,g,strict=True)):
  ref=refs[i] if index==0 else hs[0]
  if ref['o']['bit']==0:hist[str(ref['v']['bit'])]+=1
  d=hs[1+index]
  if d is None:continue
  Q,T=gr[index];bits=np.array([[v[0] for v in t] for t in T])
  wins=(bits==3).sum(0)
  def y(q):return int(wins[Q.index(q)])
  a=ref['a'];C=d['cells'];m=C['rr']['menu']
  pick={k:t['menu'][t['pick']] for k,t in C.items()}
  nom={k:t['menu'][t['j']] for k,t in C.items()}
  best=pick['ss'];f=pick['rr']
  ranks=np.argsort(-np.diff(-1/(1+np.exp(-C['rr']['raw'][:,5:7].astype(float))),axis=1).flatten()[1:],kind='stable')+1
  assert ranks[0]==C['rr']['j']
  code='same' if best==f else 'outside' if best not in m else 'held_A' if best==a else 'declined' if best==nom['rr'] else 'outranked'
  row=dict(r=ref['r'],first=a,axis=ref['v']['bit'],category=code,
        strong=best,full=f,nominee=nom['rr'],rank=None if best not in m or best==a else 1+list(ranks).index(m.index(best)),
        A=y(a),rr=y(f),ss=y(best),rs=y(pick['rs']),sr=y(pick['sr']),strong_gain=y(best)-y(a))
  rows.append(row)
  event={}
  for k,t in C.items():
   new=bits[:,Q.index(nom[k])]==3;prior=bits[:,0]==3
   event[k]=dict(n=1,sw=int(t['pick']!=0),net=y(pick[k])-y(a),proposal=y(nom[k])-y(a),raw=(y(nom[k])-y(a))*int(t['raw_gain']>0),
       reject=(y(nom[k])-y(a))*int(t['pick']==0),pred=32*t['delta']*int(t['pick']!=0),
       rescue=int((new&~prior).sum())*int(t['pick']!=0),harm=int((prior&~new).sum())*int(t['pick']!=0))
  events.append(event)
 summary={k:{j:sum(e[k][j] for e in events) for j in events[0][k]} for k in events[0]}
 return dict(hist=dict(hist),categories={k:agg([r for r in rows if r['category']==k]) for k in ['outside','held_A','declined','outranked','same']},
   missing_positive=sorted([r for r in rows if r['category']=='outside' and r['strong_gain']>0],key=lambda r:-r['strong_gain']),
   percell=summary,rows=rows)
def agg(z):
 return dict(n=len(z),**{k:sum(r[k]-r['A'] for r in z) for k in ('rr','rs','sr','ss')},gap=sum(r['rr']-r['ss'] for r in z))
if __name__=='__main__':
 assert read('RESULTS.json')['decision']=='STOP_X'
 refs=raw('base/shared.pkl')
 d={k:detail(arm,k,i,refs) for k,arm,i in [('base','base',0),('fixed','align',0),('auto','align',1)]}
 x,y=[{r['r']:r for r in d[k]['rows']} for k in ('fixed','auto')]
 both=set(x)&set(y);same={r for r in both if x[r]['first']==y[r]['first']}
 d['change']={k:{a:agg([m[i] for i in sorted(v) if i in m]) for a,m in [('fixed',x),('auto',y)]}
  for k,v in [('same',same),('other',both-same),('lost',set(x)-both),('new',set(y)-both)]}
 assert all(x[i]==y[i] for i in same)
 a,b=[raw(k+'/x.flow') for k in ['base','align']]
 z=np.array([[[sum(b['loss'] for b in g['blocks']) for g in r] for r in w] for w in [a,b]])
 d['flow_diff']={k:ci(v) for k,v in zip(['RFL_fewer','strong_fewer','change_margin'],[z[0,:,0]-z[1,:,0],z[0,:,1]-z[1,:,1],(z[1,:,1]-z[1,:,0])-(z[0,:,1]-z[0,:,0])])}
 save('diagnosis.json',d)
 for k in ('base','fixed','auto'):
  v=d[k];print(k,v['hist'],v['categories'],len(v['missing_positive']),v['missing_positive'][:1])
  for a,b in v['percell'].items():print(a,b)
 print(d['change'],d['flow_diff'])
