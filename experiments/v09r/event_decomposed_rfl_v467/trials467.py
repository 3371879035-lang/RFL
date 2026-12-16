from train467 import *
def obs(z):return dict(bit=z['bit'],loss=[firstloss(z,m) for m in (2,1)],hits=z['hits'])
def view(mode,k,pairs):return None if mode=='sealed' else pairs[(k+int(mode=='shuffle'))%4]
def fold(r,net):
 law=n.schedule(r,'s')[0];v=run(spec(r,0,0,law),r);first=decide(net,'rfl',v);pre=dict(initial=obs(v),initial_hash=dig(v),first=first);h=dig(pre);p=first['pg'];pairs=[]
 for k in range(4):
  s=spec(r,0,50+k,law);pairs.append((run(s,r),run(s,r,p)))
 rows=[]
 for k,(a,b) in enumerate(pairs):
  arms={m:decide(net,'rfl',v,p,view(m,k,pairs),{}) for m in ('true','shuffle','sealed')}
  rows.append(dict(k=k,pre=h,old=obs(a),tested=obs(b),second=arms,paired_steps=len(a['state'])+len(b['state'])))
 return dict(root=r,pre=pre,rows=rows)
def chain_grades(root,z):
 r=root;law=n.schedule(r,'s')[0];p=absolute(z['pre']['first']['pg']);res=[]
 for row in z['rows']:
  arms={}
  for name,pr in row['second'].items():
   q=absolute(pr['pg']);arms[name]=[chain(spec(r,0,8000+8*row['k']+t,law),r,p,q,True) for t in range(4)] if len(p)==1 and len(q)==2 and p==q[:1] else []
  res.append(arms)
 return res
def score(z):return float(bits(z)@np.array([.25,.25,.5]))
def transfer(r,net):
 a,_,b=n.schedule(r,'pair');v=run(spec(r,0,0,a),r);p=decide(net,'rfl',v)['pg']
 def reports(e,law,start,count):
  out=[]
  for t in range(start,start+count):
   s=spec(r,e,t,law);o,z=run(s,r),run(s,r,p);out.append(dict(old=o['bit'],new=z['bit'],fired=bool(z['hits'] and any(z['hits']))))
  return out
 old=reports(0,a,14,3);branches=[]
 def dif(row):
  u=lambda b:np.array([bool(b&2),bool(b&1),.25*bool(b&2)+.25*bool(b&1)+.5*(b==3)],'f')
  return u(row['new'])-u(row['old'])
 initial=np.sum([dif(x) for x in old],axis=0);claims=initial>0
 for law in (a,b):
  receipt=reports(1,law,19,4);fired=[q for q in receipt if q['fired']]
  contrad=(np.sum([dif(q) for q in fired],axis=0)<0) if fired else np.zeros(3,bool)
  dropped=(claims & contrad).tolist();pg=p if claims[2] and not dropped[2] else ()
  branches.append(dict(receipt=receipt,dropped=dropped,deploy=pg))
 return dict(candidate=p,source=old,claims=claims.tolist(),branches=branches)
def transfer_grades(r,x):
 a,_,b=n.schedule(r,'pair');out=[]
 for law,br in zip((a,b),x['branches']):
  out.append([[run(spec(r,1,t,law),r,absolute(pg),True)['bit'] for pg in (x['candidate'],br['deploy'],())] for t in range(8100,8116)])
 return out
def online_update(net,opt,role,v,parent,ans,mem,choice,pair):
 tab=dict(options(v,parent));pg=choice['pg'];opts=[(pg,tab[pg])];y=bits(pair[1])[None];d=y-bits(pair[0]);trainbatch(net,opt,[(*inputs(v,ans,mem,opts),y,d)],role)
def live(r,net,role):
 net=copy.deepcopy(net);opt=torch.optim.SGD(net.parameters(),lr=.0008);a,_,b=n.schedule(r,'pair');held=();mem={};blocks=[];ref=[];updates=0
 for j in range(8):
  law=a if j<4 else b;left=112;ep=[];p=held;ans=None;k=0
  while left:
   v=run(spec(r,j,10+3*k,law),r,held,cap=left);left-=len(v['state']);ep.append([len(v['state']),v['bit']])
   if v['bit'] is None:break
   if j==0 and k==0:ref=[m for m in (2,1) if firstloss(v,m) is not None]
   parent=p if ans is not None else held;chosen=decide(net,role,v,parent,ans,mem);p=chosen['pg'];pair=[]
   for patch in (held,p):
    if not left:break
    z=run(spec(r,j,11+3*k,law),r,patch,cap=left);left-=len(z['state']);ep.append([len(z['state']),z['bit']])
    if z['bit'] is None:break
    pair.append(z)
   if len(pair)==2:
    online_update(net,opt,role,v,parent,ans,mem,chosen,pair);updates+=1
    if score(pair[1])>score(pair[0]):held=p
    ans=tuple(pair);mem={'p':p,'pair':ans}
   k+=1
  blocks.append(dict(pg=held,episodes=ep))
 return dict(root=r,events=ref,blocks=blocks,gradient_updates=updates)
def live_grades(r,x):
 a,_,b=n.schedule(r,'pair');out=[]
 for j,row in enumerate(x['blocks']):
  vals=[]
  for t in range(8200,8216):
   s=spec(r,j,t,a if j<4 else b);o,z=[run(s,r,p,True) for p in ((),absolute(row['pg']))];vals.append([o['bit'],z['bit'],[firstloss(o,m)!=None for m in (2,1)],[firstloss(z,m)!=None for m in (2,1)]])
  out.append(vals)
 return out
def wiring(r):
 torch.manual_seed(467);net=Net();law=n.schedule(r,'s')[0];s=spec(r,0,0,law);v=run(s,r);ref=n.oracle(r,0,law);assert v==run(s,r,full=True) and all(ref[k]==v[k] for k in ('state','executed','submitted','request','bit'))
 a=next(iter(atoms(v)));z=run(s,r,(a,));c=next(c for c,i in atoms(z).items() if i>0 and c[:3]!=a[:3]);ab=run(s,r,(a,c));assert ab==run(s,r,(a,c),True) and all(ab['hits'])
 fs=[dig(decide(net,'rfl',v)) for _ in range(3)];assert len(set(fs))==1 and view('sealed',0,[(v,z)]*4) is None
 return dict(root=r,identical=True,double_hits=ab['hits'],pre=fs,sealed_null=True)

