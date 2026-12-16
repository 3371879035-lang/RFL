"""Frozen checkpoints, unchanged physically completed held slates. This code cannot call the environment."""
import argparse
from read391 import E,js,dat,write,Program,categories,util,Counter,defaultdict,np,ProcessPoolExecutor
def go(z):
 r,i,sn,nb=z;p=r/str(i);D=defaultdict(Counter)
 for j in range(nb):
  b=p/f'{j:03}_blind';F=dat(b/'before_first.npz');O=dat(b/'before_terminal.npz');T=dat(b/'terminal_bits.npz')
  for k in 'UT':
   t=k+'_';idx=O[t+'sel'];A=O[t+'arr'][idx];N=O[t+'nom'][idx];P=F[t+'pre'][idx];L=O[t+'obs'][idx];C=categories(T[t+'bits'],F[t+'g'][idx]);Y=util(C);ix=np.arange(len(P));valid=A[...,None]&(np.arange(-1,4)!=N[...,None])
   for name in sn:
    f=js(p/(name+'.json'))[k]
    for role in ('current','retained'):
     for m in ('open','receipt','live','scalar'):
      v=Program.load(f[role+'_'+m]);u=v.start(P[:,0])[0];ac,pro,_=v.respond(P,L,A,N)
      a0=Y[ix,u,ac[ix,u]+1];M=D[k+'/'+name+'/'+role+'_'+m]
      M.update(n=len(a0),safe=int((a0>0).sum()),lost=int((a0<0).sum()),net=int(a0.sum()),alternate=int(u.sum()),fixed_reference_net=int(Y[ix,0,ac[:,0]+1].sum()),fixed_challenger_net=int(Y[ix,1,ac[:,1]+1].sum()),effective=int(((ac[ix,u]>=0)&(ac[ix,u]!=N[ix,u])&A[ix,u]).sum()))
      if m!='scalar':
       y=np.eye(4)[C[valid]];p0=pro[valid];M.update(forecasts=len(y),brier=float(np.square(p0-y).sum()),loss_brier=float(np.square(p0[:,2:].sum(1)-y[:,2:].sum(1)).sum()))
 return i,D
def main():
 a=argparse.ArgumentParser();a.add_argument('--wire',action='store_true');w=a.parse_args().wire;r=E/('wire1' if w else 'run1');e=js(r/'exit.json');assert e['complete'];c=js(r/'start.json')['cfg'];s=['initial']+['time_'+str(t) for t in (600,1200) if (r/str(c['sources'][0])/('time_'+str(t)+'.json')).is_file()]+['frozen'];o=r/'checkpoints';o.mkdir();D=defaultdict(Counter)
 with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as ex:
  for i,v in ex.map(go,[(r,i,s,c['blind_panels']) for i in c['sources']]):
   write(o/f'{i}.json',v)
   for key,m in v.items():D[key].update(m)
 write(o/'summary.json',dict(times=js(r/'train_end.json'),actions=D))
if __name__=='__main__':main()
