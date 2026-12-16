from report424 import *
from collections import defaultdict
def run(rr):
 n=len(rr)
 if not n:return {'n':0}
 def feat(r):
  m=np.r_[0,r['m']];yf=np.r_[0,np.asarray(r['fold_half']).sum(0)/32];base=r['base'];q=r['q'];a=r['actions'];unlock=max(m[base+1],m[q+1],0.)-m[base+1];I=r['exp_voi'];return [I,I+unlock,yf[a['full']+1]-yf[a['unread']+1],yf[a['unread']+1]-yf[base+1],r['step'],unlock]
 val=np.array([feat(r) for r in rr]);bins=defaultdict(list)
 for ix,r in enumerate(rr):bins[r['i'],r['w'],r['k']].append(ix)
 def quota(col):
  weights=np.zeros(n)
  for ix in bins.values():
   kk=len(ix)//4
   if col is None:weights[ix]=kk/len(ix)
   else:
    order=sorted(ix,key=lambda j:(-val[j,col],*map(int,rr[j]['u'].split(':'))));weights[order[:kk]]=1
  return weights
 methods={}
 for nm,w in [('all',np.ones(n)),('information',quota(0)),('total',quota(1)),('same_count_uniform_expectation',quota(None))]:
  m=w.sum();sub={'tickets':int(round(m)),'verification_steps':float(w@val[:,4]),'observed_information_per_original':float(w@val[:,2]/n),'observed_menu_or_rechoice_per_original':float(w@val[:,3]/n),'total_over_stop_per_original':float(w@(val[:,2]+val[:,3])/n),'pred_information_per_original':float(w@val[:,0]/n),'pred_menu_per_original':float(w@val[:,5]/n)};methods[nm]=sub
 return dict(n=n,per_block_quarter=True,methods=methods)
if __name__=='__main__':
 o=P24/sys.argv[1];rr=allrows(o);out={k:run([r for r in rr if r['inc']==i]) for i,k in enumerate(('open','supported'))};dump(o/'ticket_analysis.json',dict(complete=True,main=sha(o/'audit.json'),analysis=sha(P24/'TICKET_ANALYSIS.md'),result=out));print(out['open'])
