from loop478 import *
import copy
from net478 import fit
def failures(log):return sum(int(l['y'] is not None and not l['y'][2]) for l in log)
def pair(c,role,m,g,base,l,visits,mode):
 alt=policy(c,role,copy.deepcopy(m),g,visits=visits,mode=mode,swap=l['t'])
 t=l['t'];a,b=base['log'],alt['log'];p=lambda x:[k for k in x if k['t']<t]
 assert p(a)==p(b)
 la,lb=([k for k in v if k['t']>=t] for v in (a,b))
 if l['k']=='probe':la,lb=lb,la
 assert la[0]['i']==l['best'] and lb[0]['i']==l['decision']['candidate'] and la[0]['decision']==lb[0]['decision']
 assert sum(k['n'] for k in la)==sum(k['n'] for k in lb)==l['left']
 compact=lambda data:[[u['n'],u['y'][2] if u['y'] else None] for u in data]
 return dict(e=c[1],t=t,pre=digest(p(a)),left=l['left'],paid=int(l['k']=='probe'),now=failures(la),ask=failures(lb),trace=[compact(la),compact(lb)],combo=base['opts'][l['decision']['candidate']][9]>=0,**l['decision'])
def fork(r):
 train=r//10**12==3525;mode='fit' if train else 'live'
 role=roles[(r//2)%2] if train else 'rfl';m=blank();rows=[]
 g=None if train else read('linear.json')[role]
 for j in range(8):
  c=context(r,j,int(j>=4));old=copy.deepcopy(m)
  b=policy(c,role,m,g,visits=7-j,mode=mode);eligible=[l for l in b['log'] if l.get('decision')]
  # Preassigned index among observed opportunities, not chosen for outcome
  k=seed(r,j,'draw')%3
  if k<len(eligible):rows.append(pair(c,role,old,g,b,eligible[k],7-j,mode))
 return dict(r=r,role=role,pairs=rows,physical=8*H+sum(z['left'] for z in rows))
if __name__=='__main__':
 a=pool(fork,roots('fork'));put('fork.json',a)
 d=fit(a);put('gated.json',d);print(d['n'],d['slope'],d['offset'],d['beta'],d['grid'],flush=True)
