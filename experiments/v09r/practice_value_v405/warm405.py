from bridge405 import *
from export404 import read
import json,time
def main():
 out=P5/sys.argv[1];out.mkdir();reader=pk(S4/'public_fit'/'model.pkl');rules=pk(S4/'recipient_fit'/'hypotheses.pkl');N=None;roots=0;rows=0;different=0;seen=set()
 for i in range(8):
  for d in sorted((S4/'reuse_pr1'/str(i)).glob('*_practice')):
   for k in 'UT':
    rr,rf,ctx,X=read(d,k)
    for v in j(d/(k+'_cases.json')):
     ed=[dict(z,e=np.array(z['e'])) for z in v['edits']];c=Static(X[v['h']],v['g'],v['menu'],ed,reader)
     if c.z is None:continue
     h=(i,k,v['root']);assert h not in seen;seen.add(h);q=c.z;idx=[c.b,c.p,7+next(ix for ix,z in enumerate(ed) if z is q)];rule=rules[i,k][q['donor']];mm=np.zeros(5)
     actual=[witness(c,[rr[res['ids'][ix]] for ix in idx],rf[res['ref']],rule) for res in v['outcomes']];nf=len(actual)
     if N is None:N=Controller(c.features(mm).shape[1],factor(c,mm,actual[0],True)[0].shape[1],len(router_x(c,mm,0,actual[0][0][0])))
     for a,obs in enumerate(actual):
      after=np.mean([yy[0] for ix,yy in enumerate(actual) if ix!=a],axis=0)
      for n in c.unique:
       w=1./(nf*len(c.unique));N.preadd(c,mm,n,obs[0][n],w);N.postadd(c,mm,obs,n,after[n],w);rows+=1
     roots+=1;different+=int(not c.same)
 N.seal();save(out/'initial.pkl',N);put(out/'result.json',dict(warm_practice_roots=roots,physical_source='V404/reuse_pr1 (practice only)',regression_rows=rows,distinct_parents=different,dimensions=[len(z.W) for z in (N.pre,N.rich,N.adv)]))
if __name__=='__main__':main()

