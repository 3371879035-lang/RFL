from loop491 import *
import copy
from net491 import fit
def failures(log):return sum(int(l['y'] is not None and not l['y'][2]) for l in log)
def pair(c,role,m,g,base,l,visits,mode,prior=None):
 alt=policy(c,role,copy.deepcopy(m),g,visits=visits,mode=mode,ask_prior=prior,swap=l['t'])
 t=l['t'];hidden=policy(c,role,copy.deepcopy(m),g,visits=visits,mode=mode,ask_prior=prior,blind=t)
 restore=policy(c,role,copy.deepcopy(m),g,visits=visits,mode=mode,ask_prior=prior,blind=t,reset=True)
 retained=policy(c,role,copy.deepcopy(m),g,visits=visits,mode=mode,ask_prior=prior,keep=t)
 a,b=base['log'],alt['log'];p=lambda x:[k for k in x if k['t']<t]
 assert p(a)==p(b)==p(hidden['log'])==p(restore['log'])==p(retained['log'])
 la,lb=([k for k in v if k['t']>=t] for v in (a,b))
 if l['k']=='probe':la,lb=lb,la
 assert la[0]['i']==l['best'] and lb[0]['i']==l['decision']['candidate'] and la[0]['decision']==lb[0]['decision']
 assert sum(k['n'] for k in la)==sum(k['n'] for k in lb)==l['left']
 lc=[k for k in hidden['log'] if k['t']>=t]
 assert lc[0]['i']==lb[0]['i'] and lc[0]['y']==lb[0]['y'] and lc[0]['n']==lb[0]['n']
 lp=[k for k in restore['log'] if k['t']>=t]
 assert lp[0]['restored'] and lp[0]['i']==lb[0]['i'] and lp[0]['n']==lb[0]['n'] and lp[0]['y']==lb[0]['y']
 assert sum(k['n'] for k in lp)==l['left']
 lk=[k for k in retained['log'] if k['t']>=t]
 assert lk[0]['i']==lb[0]['i'] and lk[0]['y']==lb[0]['y'] and lk[0]['n']==lb[0]['n']
 assert len(lk)<2 or lk[1]['i']==l['best']
 assert sum(u['n'] for u in lk)==l['left']
 compact=lambda data:[[u['n'],u['y'][2] if u['y'] else None] for u in data]
 return dict(e=c[1],t=t,pre=digest(p(a)),left=l['left'],paid=int(l['k']=='probe'),now=failures(la),ask=failures(lb),masked=failures(lc),restore=failures(lp),keep=failures(lk),trace=[compact(la),compact(lb),compact(lc),compact(lp),compact(lk)],combo=base['opts'][l['decision']['candidate']][9]>=0,**l['decision'])
def fork(r):
 train=r//10**12==6125;mode='fit' if train else 'live'
 role=roles[(r//2)%2] if train else 'rfl';m=blank();rows=[]
 g=None if train else read('linear.json')[role];cost=8*H
 startj=seed(r,'pick')%8;eligible={}
 for j in range(8):
  c=context(r,j,int(j>=4));old=copy.deepcopy(m)
  b=policy(c,role,m,g,visits=7-j,mode=mode)
  if b['initial_count']>1:eligible[j]=old
 assert eligible, r
 for j in [min(eligible,key=lambda h:(h-startj)%8)]:
  c=context(r,j,int(j>=4));old=eligible[j]
  for k in (int(seed(r,'when')%3),0):
   u=policy(c,role,copy.deepcopy(old),g,visits=7-j,mode=mode,draw=k)
   if isinstance(u,tuple) and not any(w['k']=='probe' for w in u[0][1]):break
  if not isinstance(u,tuple):continue
  snap,d=u;s,L,turn,fr=snap;left=H-s['steps'];choices=challengers(s,d)
  cache={}
  def simulate(i,t,mask=False):
   nonlocal cost
   st=copy.deepcopy(snap)
   a=policy(c,role,st[0]['m'],g,visits=7-j,mode=mode,snap=st,forced=i,offset=1000*t,blind=101+turn if mask in (1,2) else None,swap=101+turn,reset=mask==2,keep=101+turn if mask==3 else None)
   after=a['log'][len(L):];assert sum(l['n'] for l in after)==left
   q=a['opts'][a['held']]
   if (t,q) not in cache:
    zz=[roll(c,20000+10*t+r0,q) for r0 in range(4)];cost+=sum(w['n'] for w in zz)
    cache[t,q]=[[w['n'],w['y'][2]] for w in zz]
   return dict(grade=cache[t,q],trace=[[l['n'],l['y'][2] if l['y'] else None] for l in after],final=a['opts'][a['held']],initial=a['opts'][i])
  now=[simulate(d['best'],t) for t in range(1,9)];cost+=left*8
  for i in choices:
   _,x=candidate(s,d,left,i);alt=[simulate(i,t) for t in range(1,9)];cost+=left*8
   hidden=[simulate(i,t,True) for t in range(1,9)];cost+=left*8
   saved=[simulate(i,t,2) for t in range(1,9)];cost+=left*8
   kept=[simulate(i,t,3) for t in range(1,9)];cost+=left*8
   assert all(s['trace'][0]==v['trace'][0] for s,v in zip(kept,alt))
   assert all(v['trace'][0]==w['trace'][0]==p['trace'][0] for v,w,p in zip(hidden,alt,saved))
   rows.append(dict(keep=kept,restore=saved,masked=hidden,e=j,turn=turn,pre=digest(L),left=left,x=x,now=now,ask=alt,value=None if train else predict_net(gate(),x)))
 assert rows
 return dict(r=r,role=role,planned=startj,eligible=list(eligible),pairs=rows,physical=cost)
if __name__=='__main__':
 with ProcessPoolExecutor(11) as ex:
  data=[]
  for u in ex.map(fork,roots('fork')):
   data.append(u)
   if len(data)%64==0:print(len(data),time.ctime(),flush=True)
  put('fork.json',data)
