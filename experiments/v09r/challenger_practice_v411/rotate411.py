"""Read only. Rotate three already-run interrogation tapes; the other five score the retained action."""
from read411 import *
from copy import copy
from leave408 import empirical
from reader410 import sym
def run(arg):
 i,out=arg;m=weights(P/read(out/'start.json')['train']/'freeze.npz');md={k:source(i,k) for k in 'UT'};prev={k:ev.oldmodel(i,k) for k in 'UT'};mu={k:legacy_model(i,k) for k in 'UT'}
 M=defaultdict(Counter);rs=defaultdict(Counter);pop=Counter()
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  tr=traces(dp);cards=read(dp/'cards.json')
  for k in 'UT':
   md0=md[k];old=prev[k].prepare(cards[k])
   for r in read(dp/(k+'_cases.json')):
    if 'q' not in r:continue
    ct=Context(tr[k,r['h']],r['g'],r['opts'],*md0);q=ct.q;d=ct.direct;A=array_y(r['future']);U=A[:,:,1];G=A[:,:,2];gbase=np.asarray([t['base'][0] for t in r['future']]);YS=U.sum(0);GS=G.sum(0);cache={};pre={};casecache={}
    oldleg=prev[k].begin_failure(old,tr[k,r['h']],r['g'],r['opts'][:4]);lq=oldleg.q
    acc={n:np.zeros(4) for n in LIVE_ROLES};miss=0
    for i0 in range(8):
     i1=(i0+1)%8;o=A[i0,q];s,c=ct.first(o);v=A[i1,s];k0=sym(o);k1=sym(v)
     if k0 not in pre:pre[k0]=promised(ct,o,md0[0].p,md0[4],m['full'])[0]
     if (k0,k1) not in cache:
      h=Question(ct,o,v);a=propose(h,m,o,v,r['perm']);a.update(advance=pre[k0],direct3=d,old_cross=c);cache[k0,k1]=a
     L=dict(cache[k0,k1]);leg=copy(oldleg);la=leg.after_diagnostic(A[i0,lq]);lb=leg.after_first_whole(A[i1,la]);L['legacy408']=lb;nom={n:s for n in MATCH+('advance',)};nom.update(direct3=d,old_cross=c,legacy408=la)
     for j in range(8):
      if j in (i0,i1):continue
      y=(YS-U[i0]-U[i1]-U[j])/5;gg=(GS-G[i0]-G[i1]-G[j])/5;gb=(gbase.sum()-gbase[i0]-gbase[i1]-gbase[j])/5
      mi=(y.max()>0 and max(y[c],y[s])<=0);miss+=int(mi)
      for n,b in L.items():
       a=nom[n];qq=d if n=='direct3' else q
       if n!='legacy408':sel=samekeep(qq,U[i0,qq],a,U[i1,a],b,U[j,b])
       elif mu[k]>0:
        tmp=copy(leg);tmp.H=list(leg.H);sel=gate408(tmp,A[j,b],mu[k])
       else:sel=empirical(a,U[i1,a],b,U[j,b])
       u=pay(y,sel);acc[n]+=np.array((u,gb+pay(gg,sel),mi and max(y[a],y[b])>0,mi and u>0))
    pop.update(n=1,miss_equiv=miss/48)
    for n,row in acc.items():
     v=row/48;M[n].update(n=1,u=v[0],goal=v[1],miss_found=v[2],miss_kept=v[3]);delta=(acc['full'][0]-row[0])/48;rs[n].update(d=delta,w=int(delta>1e-12),l=int(delta< -1e-12),t=int(abs(delta)<=1e-12))
 return dict(i=i,mech=pop,metrics=M,pairs=rs)
def main():
 mode,name=sys.argv[1:3];out=P/name;assert read(out/'exit.json')['complete'] and read(out/'start.json')['mode']==mode;ids=modes(mode)
 with ProcessPoolExecutor(len(ids)) as ex:rr=list(ex.map(run,[(i,out) for i in ids]))
 dump(out/'rotated.json',dict(sources=rr,reader=sha(Path(__file__)),new_simulations=0,rotations_per_root=48));print([(v['i'],v['mech']['n']) for v in rr])
if __name__=='__main__':main()
