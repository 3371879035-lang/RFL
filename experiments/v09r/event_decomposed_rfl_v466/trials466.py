from learn466 import *
def view(mode,k,pairs):
 if mode=='sealed':return None
 return pairs[(k+(mode=='shuffle'))%len(pairs)]
def wire(r):
 torch.manual_seed(466);net=Net().eval();law=n.schedule(r,'s')[0];s=spec(r,0,0,law);v=run(s,r);full=run(s,r,full=True);ref=n.oracle(r,0,law)
 native=v==full and all(ref[k]==v[k] for k in ('state','executed','request','submitted','bit'))
 # Construct a wiring fixture, not a learning example: require 2 *actually executed* clauses.
 a=next(iter(atoms(v)));u=run(s,r,(a,));c=next(c for c,t in atoms(u).items() if t>0 and c!=a and (c[0],c[1],c[2])!=a[:3])
 pg=(a,c);z=run(s,r,pg);closed=z==run(s,r,pg,True) and all(z['hits'])
 pre=[decide(net,v,()) for _ in range(3)];pairs=[(v,z),(v,u)]
 z1=inputs(v,pg,view('sealed',0,pairs),{});z2=inputs(v,pg,view('sealed',0,list(reversed(pairs))),{})
 invisible=all(np.array_equal(x,y) for x,y in zip(z1,z2)) and not z1[0][:,15:].any() and view('sealed',0,pairs) is None
 assert native and closed and invisible and len(set(map(dig,pre)))==1
 return dict(root=r,native=native,closed=bool(closed),hits=z['hits'],pre=list(map(dig,pre)),sealed=bool(invisible))
def forks(r,net):
 law=n.schedule(r,'s')[0];v=run(spec(r,0,0,law),r);first=decide(net,v,());p=first['pg'];pairs=[]
 pre=dict(first=first,initial_hash=dig(v));h=dig(pre)
 for k in range(4):
  s=spec(r,0,50+k,law);pairs.append((run(s,r),run(s,r,p)))
 rows=[]
 for k,(a,b) in enumerate(pairs):
  rows.append(dict(k=k,pre=h,old=dict(bit=a['bit'],event=labels(a)),tested=dict(bit=b['bit'],event=labels(b)),repair=repaired(a,b),cost=len(a['state'])+len(b['state']),
   second={mode:decide(net,v,p,view(mode,k,pairs),{}) for mode in ('true','sealed','shuffle')}))
 return dict(root=r,pre=pre,rows=rows)
def verify_branches(z):
 r=z['root'];law=n.schedule(r,'s')[0];p=absolute(z['pre']['first']['pg']);out=[]
 for row in z['rows']:
  arm={}
  for mode,entry in row['second'].items():
   q=absolute(entry['pg'])
   arm[mode]=chain(spec(r,0,8000+row['k'],law),r,p,q,True) if len(p)==1 and len(q)==2 and q[0]==p[0] else None
  out.append(arm)
 return out
def transfer(r,net):
 a,_,b=n.schedule(r,'pair');s=spec(r,0,10,a);v=run(s,r);q=decide(net,v,())['pg'];s=spec(r,0,11,a);pair=(run(s,r),run(s,r,q))
 held=q if utility(pair[1])>utility(pair[0]) else ();mem=remember(q,pair,held);branches=[]
 for law in (a,b):
  s=spec(r,1,10,law);v=run(s,r,held)
  # Retest the past adoption against the original, not merely an apparent similarity in context.
  s=spec(r,1,11,law);ans=(run(s,r),run(s,r,held));proposal=decide(net,v,held,ans,mem)['pg']
  contradiction=utility(ans[0])>utility(ans[1])
  current=() if contradiction else held
  s=spec(r,1,12,law);base,test=run(s,r,current),run(s,r,proposal)
  if utility(test)>utility(base):current=proposal
  branches.append(dict(held=held,pg=current,contradiction=contradiction,trial_bits=[ans[0]['bit'],ans[1]['bit']],source_bits=[x['bit'] for x in pair]))
 return branches
def grade_transfer(r,branches):
 a,_,b=n.schedule(r,'pair');out=[]
 for law,row in zip((a,b),branches):
  out.append([[run(spec(r,1,t,law),r,absolute(row[k]),True)['bit'] for k in ('held','pg')] for t in range(8100,8116)])
 return out
def live(r,net):
 # Both arms can learn from their own online trials: paid pair chooses installation and is fed to the next decoder.
 a,_,b=n.schedule(r,'pair');held=();mem={};blocks=[];ref=None
 for j in range(8):
  law=a if j<4 else b;left=112;bits=[];p=held;ans=None;k=0
  while left:
   v=run(spec(r,j,10+3*k,law),r,held,cap=left);left-=len(v['state'])
   if v['bit'] is None:break
   bits.append(v['bit'])
   if ref is None:ref=[m for m in (2,1) if firstloss(v,m) is not None]
   parent=p if ans is not None else held
   p=decide(net,v,parent,ans,mem)['pg'];pair=[]
   for pg in (held,p):
    if not left:break
    o=run(spec(r,j,11+3*k,law),r,pg,cap=left);left-=len(o['state'])
    if o['bit'] is None:break
    pair.append(o);bits.append(o['bit'])
   if len(pair)<2:continue
   ans=tuple(pair)
   if utility(pair[1])>utility(pair[0]):held=p
   mem=remember(p,pair,held);k+=1
  blocks.append(dict(pg=held,bits=bits,steps=112-left))
 return dict(root=r,events=ref,blocks=blocks)
def grade_live(r,stream):
 a,_,b=n.schedule(r,'pair');grades=[]
 for j,row in enumerate(stream['blocks']):
  data=[]
  for t in range(8200,8216):
   s=spec(r,j,t,a if j<4 else b);o=run(s,r,full=True);v=run(s,r,absolute(row['pg']),True)
   data.append(dict(bit=v['bit'],original=labels(o),tested=labels(v)))
  grades.append(data)
 return grades

