"""Post-stop description, no policy imports, only archived T grades."""
from audit524 import *
z=read('RESULTS.json')
assert z['decision']=='STOP_T' and not Path('lockA.json').exists()
chain('T')
c=z['T']['coverage']
p=c['post']['rows']
d={i['root']:i for i in c['details']}
gr=raw('T.cgrade')
grade=[s for s in gr if s]
assert len(grade)==len(p)==148
rows=[]
for h,gs in zip(p,grade,strict=True):
 y=np.array([[f['decisions']['pick'][1]['bit'],f['challenger']['bit']] for f in gs])
 a,b=y.T
 yes=h['delta']>0
 sign=h['p'][0]>h['p'][1]
 g=int((b==3).sum()-(a==3).sum())
 assert g==round(32*(h['obs'][0]-h['obs'][1]))
 v=d[h['root']]
 assert v['wins'][1]-v['AO'][0]==yes*g
 rows.append(dict(root=h['root'],axis=h['axis'],yes=yes,sign=sign,forecast=h['delta']*32,
  gain=g,tapes=h['strict'],choice=v['choice'],matrix=np.bincount(4*a+b,minlength=16).reshape(4,4)))
def breakdown(x):
 if not x:return dict(n=0)
 m=np.sum([r['matrix'] for r in x],0)
 out=dict(n=len(x),forecast=sum(r['forecast'] for r in x),gain=sum(r['gain'] for r in x),rescue=sum(m[:3,3]),harm=sum(m[3,:3]),matrix=m,strict=sum(r['tapes']>0 for r in x),tapes=sum(r['tapes'] for r in x),wtl=[sum(np.sign(r['gain'])==v for r in x) for v in [1,0,-1]])
 assert out['gain']==out['rescue']-out['harm']
 return out
accepted=sorted([r for r in rows if r['yes']],key=lambda r:r['forecast'])
s={f'Q{k+1}':breakdown(accepted[k*31:(k+1)*31]) for k in range(4)}
for j in (0,1):
 for k in (0,1):
  s[f'raw{j}_cal{k}']=breakdown([r for r in rows if r['yes']==k and r['sign']==j])
for k in [1,2]:
 s['accept_axis'+str(k)]=breakdown([r for r in accepted if r['axis']==k])
for k in ('B','O','AB'):s[k]=breakdown([r for r in accepted if r['choice']==k])
s['accepted']=breakdown(accepted)
s['rejected']=breakdown([r for r in rows if not r['yes']])
s['strict_accepted']=breakdown([r for r in accepted if r['tapes']>0])
for k,v in s.items():print(k,*(v.get(a) for a in ('n','forecast','gain','rescue','harm','strict','tapes','wtl')))
print(s['accepted']['matrix'])
decisions={}
for name,fn in [('cal',lambda r:r['yes']),('raw',lambda r:r['sign']),('all_accepted',lambda r:1),('cal_minus_raw',lambda r:int(r['yes'])-int(r['sign']))]:
 g=[fn(r)*r['gain'] for r in rows];decisions[name]=dict(net=sum(g),ci=ci(np.array(g)/32))
print(decisions)
save('diagnosis.json',dict(subsets=s,decisions=decisions,rows=rows))
