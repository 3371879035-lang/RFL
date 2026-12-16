from source426 import *
def discovery(Y,X,O):
 rules=[]
 for q in (0,1):
  x=X[:,:,q];y=Y[:,:,q];ok=DU[O[:,8:,q]]==0;mu=[y[:,:12].mean(1),y[:,12:].mean(1)];best=[]
  for d in range(8):
   per=[]
   for ds in (1,-1):
    vals=x[:,:4,12+d]*ds;pos=vals[(vals>0)&(x[:,:4,3]>0)];cuts=sorted(set([0.,float(np.median(pos))] if len(pos) else [0.]))
    for cut in cuts:
     r=dict(q=q,d=d,ds=ds,cut=cut);a=fingerprint(x[:,:4],r);b=fingerprint(x[:,4:8],r);p=np.bincount(a,minlength=3)/len(a);g=[a==h for h in (0,1)]
     if min(p[:2])<.025:continue
     rep=min(float(np.mean(b[g[h]]==h)-np.mean(b==h)) for h in (0,1));gd=[float(m[g[0]].mean()-m[g[1]].mean()) for m in mu];util=max(0,gd[0]*gd[1]);balance=2*p[0]*p[1]/(p[0]+p[1])
     if min(rep,util)<=0:continue
     for e in range(8):
      if e==d:continue
      for es in (1,-1):
       rr=dict(**r,e=e,es=es);c=event(x[:,8:],rr);v=ok&(c!=2);pp=[]
       for h in (0,1):
        vv=v[g[h]];pp.append(float(((c[g[h]]==0)&vv).sum()/max(vv.sum(),1)))
       sc=balance*rep*util*(pp[0]-pp[1])**2;per.append(dict(**rr,merit=float(sc),A_observable_yes=pp,A_utility_gap=gd,A_mode_freq=p.tolist(),A_reproducibility=rep))
   if per:best.append(max(per,key=lambda t:t['merit']))
  rules+=sorted(best,key=lambda v:-v['merit'])[:4]
 return rules
def main():
 o=P26/'fit';o.mkdir();B,_=archive();E,I,O,Y,X=reads(B,V21/'practice1',P22/'trace_archive');ida,ix=np.unique(I,return_index=True);rules=discovery(Y[ix],X[ix],O[ix]);del E,I,O,Y,X
 E,I,O,Y,X=reads(B,P22/'practice1',P22/'trace_new');idb,ix=np.unique(I,return_index=True);assert not np.intersect1d(ida,idb).size and all(any(r['q']==q for r in rules) for q in (0,1));O,Y,X=O[ix],Y[ix],X[ix];H=[];mid=[];late=[]
 for r in rules:
  xx=X[:,:,r['q']];H.append(fingerprint(xx[:,:4],r));evs=event(xx,r);mid.append(evs[:,4:8]);late.append(evs[:,8:12])
 f=o/'historical.npz';np.savez_compressed(f,emb=E[ix],ids=idb,O=O[:,4:12],Y=Y.mean(1),H=np.stack(H,axis=1),mid=np.stack(mid,axis=1),late=np.stack(late,axis=1))
 dump(o/'library.json',dict(complete=True,bank=sha(f),A_roots=len(ida),B_roots=len(idb),intersect=0,rules=rules,wording=[docrule(r) for r in rules],plan=sha(P26/'PROTOCOL.md'),versions={n:sha(P26/n) for n in ('source426.py','archive426.py')}));print([(r['q'],r['d'],r['e'],r['A_observable_yes']) for r in rules])
if __name__=='__main__':main()
