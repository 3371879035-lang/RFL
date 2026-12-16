from stats528 import *
from verifyTick import verify_episode
from powerpilot import continuous,ALPHA
ALPHA['mechanism']=.05/7
def check_decision(u,k,arm,old,new):
 p=1/(1+np.exp(-np.clip(u['out'].astype(float),-30,30)))
 Q=u['Q'];ax=u['v']['bit']
 if not u['partial']:
  vals=p[:,2]>=p[0,2];v=u['out'][:,9].copy();v[0]=0;v[~vals]=-np.inf
  assert tuple(u[k])==(int(v.argmax()),)*2
  return
 assert len(Q)==16 and Q[:2]==[u['a'],()] and all(Q[i+1]==u['a']+Q[i] for i in range(2,16,2))
 margin=p[1:,5]-p[1:,6]
 model=old if k=='base' else new
 if k=='new':
  P=p[1:][:,[5,6,6+ax,9-ax,ax-1,2-ax,2]]
  margin+=((P-P.mean(0))@new[arm+'rank'].T).mean(1)
 j=int(1+margin.argmax());assert j==u[k][0]
 x=np.r_[p[j,5:9],margin[j-1]-np.sort(margin)[-2],p[j,2]-p[0,2],p[0,2],p[j,2],p[j,:2],p[0,:2],int(ax==1),int(not Q[j]),int(len(Q[j])==2),(j//2)/7,margin.std(),p[j,6+ax]]
 w=model[arm]
 if w.shape[1]==26:
  flags=[int(len(Q[j])==i) for i in (2,1,0)]
  x=np.r_[x,flags[1],np.outer(flags,x[2:4]).ravel()]
 assert u[k][1]==(j if (w@np.r_[1,x]).mean()>0 else 0)
def chains():
 P=raw('chain.plan');Y=raw('chain.grade')
 old=dict(np.load('active/post.npz'));new=dict(np.load('matched531.npz'))
 assert len(P)==len(Y)==2048
 rows=[]
 for i,(h,tapes) in enumerate(zip(P,Y)):
  assert h['r']==15700300000000000+i
  o=h['o'];verify_episode(o,())
  if o['bit']!=0:assert not tapes and not h['arms'];continue
  assert [t for t,_ in tapes]==list(range(701,733)) and list(h['arms'])==list('rsd')
  for t,c in tapes:
   for q,v in c.items():verify_episode(v,q)
  row=dict(root=h['r'])
  for arm,u in h['arms'].items():
   a=u['a'];v=u['v'];verify_episode(v,a)
   assert a==u['Q'][0] and len(a)==1
   assert u['partial']==(v['bit'] in (1,2) and o['executed']!=v['executed'])
   for k in ('base','new'):
    check_decision(u,k,arm,old,new)
    j,idx=u[k];f=u['Q'][idx];b=u['Q'][j]
    M=np.zeros((4,4),int);N=M.copy();hits=[]
    for t,c in tapes:
     tr=[c[q] for q in ((),a,f[1:],f)]
     O,A,B,F=[d['bit'] for d in tr]
     M[A,F]+=1;N[A,c[b]['bit']]+=1
     if u['partial'] and len(f)==2 and f[:1]==a and O==0 and A in (1,2) and B in (1,2) and F==3 and all(any(x!=y for x,y in zip(tr[l]['executed'],tr[r]['executed'])) for l,r in [(0,1),(0,2),(1,3),(2,3)]):hits.append(t)
    row[arm+str(int(k=='new'))]=dict(A=int(M[3].sum()),F=int(M[:,3].sum()),rescue=int(M[:3,3].sum()),harm=int(M[3,:3].sum()),axis=v['bit'],local=u['partial'],j=j,pick=idx,hit=hits,M=M,N=N)
  rows.append(row)
 save('chain_rows.json',rows)
 out={}
 for key in ['r0','s0','d0','r1','s1','d1']:
  seq=[r[key] for r in rows];local=[s for s in seq if s['local']]
  net=np.array([s['F']-s['A'] for s in local]);M=sum(s['M'] for s in local)
  c=ci(net/32)
  out[key]=dict(roots=len(rows),local=len(local),strict=sum(bool(s['hit']) for s in local),tapes=sum(len(s['hit']) for s in local),A=sum(s['A'] for s in seq),F=sum(s['F'] for s in seq),M=M,N=sum(s['N'] for s in local),net=net.sum(),hold=c,rescue=M[:3,3].sum(),harm=M[3,:3].sum(),power=continuous(c,2048,'mechanism','chain'))
 for key in ['r0','s1','d1','s0','d0']:
  f=np.array([r['r1']['F']-r[key]['F'] for r in rows]);a=np.array([r['r1']['A']-r[key]['A'] for r in rows])
  out['r1-'+key]=dict(net=f.sum(),first=a.sum(),second=(f-a).sum(),ci=ci(f/32))
 loc=[r for r in rows if r['r1']['local']]
 out['paired']=dict(changed=sum(v['r1']['j']!=v['r0']['j'] for v in loc),delta=ci([(v['r1']['F']-v['r0']['F'])/32 for v in loc]),harm_reduction=ci([(v['r0']['harm']-v['r1']['harm'])/32 for v in loc]))
 x=out['r1'];y=out['r0']
 gates=dict(hold=x['hold']['lo']>0,protect=y['harm']>0 and x['harm']*10<=9*y['harm'],holdpower=(x['power']['needed'] or 10**10)<=3800)
 return out,gates
