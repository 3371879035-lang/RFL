from report421 import *
def calc(rows):
 if not rows:return dict(n=0)
 z=sorted(rows,key=lambda r:(r['i'],r['w'],0 if r['k']=='U' else 1)) # stable: within each stratum already in issuance order
 n=len(z);g={};A={};Q={};steps={};f=np.array([r['first'] for r in z]);U=np.c_[np.zeros(n),np.array([r['Yhalf'] for r in z]).mean(1)/16];I=np.arange(n);st=np.array([r['card']['oldstop'] for r in z]);u0=U[I,st+1]
 for t,r in enumerate(z):g.setdefault((r['i'],r['w'],r['k']),[]).append(t)
 for a in z[0]['card']['arms']:
  Q[a]=np.asarray([r['card']['arms'][a][0] for r in z]);act=np.asarray([[v[a] for v in r['actions']] for r in z]);A[a]=U[I[:,None],act+1];steps[a]=np.asarray([r['steps'][0][q] for r,q in zip(z,Q[a])])
 gap=A['other']-A['repeat'];X={}
 for a in ['new','oldQ_newRead']:
  switch=(Q[a]!=f).astype(float);rate=np.empty(n)
  for ids in g.values():rate[ids]=switch[ids].mean()
  matched=A['repeat']+rate[:,None]*gap;act=A['repeat']+switch[:,None]*gap;np.testing.assert_array_equal(act,A[a]);X[a]=dict(rate=rate,matched=matched,assign=act-matched)
 freq=X['new']['matched']-X['oldQ_newRead']['matched'];assign=X['new']['assign']-X['oldQ_newRead']['assign'];net=A['new']-A['oldQ_newRead'];assert np.max(abs(freq+assign-net))<1e-8
 time={}
 for a in ('old','oldQ_newRead','plain_practice','oldQ_emp'):
  x='new';y=a;wx=np.cumsum(steps[x]);wy=np.cumsum(steps[y]);B=int(min(wx[-1],wy[-1]));mx=wx<=B;my=wy<=B
  gain=(A[x][:,0]-u0)*mx-(A[y][:,0]-u0)*my;time[a]=dict(common_budget=B,complete=[int(mx.sum()),int(my.sum())],observed_cost=[int(steps[x][mx].sum()),int(steps[y][my].sum())],per_eligible_gain=float(gain.mean()))
 return dict(n=n,strata=len(g),gain_over_frequency_matched={a:v['assign'].mean(0).tolist() for a,v in X.items()},question_gain_vs_old_same_reader=net.mean(0).tolist(),from_changed_frequency=freq.mean(0).tolist(),from_changed_case_assignment=assign.mean(0).tolist(),common_step_budget=time)
if __name__=='__main__':
 o=P/sys.argv[1];z=loadrows(o);out={k:calc([r for r in z if r['inc']==i]) for i,k in [(0,'open'),(1,'supported')]};dump(o/'assignment.json',dict(complete=True,result=out,protocol=sha(P/'ASSIGNMENT.md'),source=sha(P/'assign421.py')));print(out)
