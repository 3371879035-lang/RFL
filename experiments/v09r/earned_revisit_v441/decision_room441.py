"""Post-readout diagnosis; no refit, no new rollouts or policy selection."""
from world441 import *
def main():
 o=W/'field';aud=rd(o/'read.json');rows=[]
 for s in aud['shards']:
  p=o/f"read_{s['i']}.json.gz";assert dig(p)==s['sha']
  with gzip.open(p,'rb') as f:rows+=json.load(f)
 N=len(rows);Y=np.asarray([r['future'] for r in rows]);I=np.asarray([r['inc'] for r in rows]);ar=np.arange(N);roots,idx,count=np.unique([r['root'] for r in rows],return_inverse=True,return_counts=True);M=len(roots);rw=1/count[idx];rng=np.random.default_rng(441006530);draw=rng.integers(M,size=(2600,M))
 def estimate(x,m):
  x=np.asarray(x,dtype=float).reshape(N,-1);m=np.asarray(m,dtype=float).reshape(N,-1);a=np.bincount(idx,weights=(x*m).mean(1)*rw,minlength=M);b=np.bincount(idx,weights=m.mean(1)*rw,minlength=M);ad=a[draw].sum(1);bd=b[draw].sum(1);return [a.sum()/b.sum(),*np.quantile(ad[bd>0]/bd[bd>0],[.025,.975])]
 outs={}
 for j,k in enumerate(('same','changed')):
  T=Y[:,j];v=T.mean(1);base=v[ar,I];diff=v-base[:,None];halves=(T[:,0::2].mean(1),T[:,1::2].mean(1));room=[];positive=[]
  for x,y in (halves,halves[::-1]):
   # Ties favor the incumbent; extrapolate only a strict improvement from one half to the other.
   best=x.argmax(1);best=np.where(x[ar,best]>x[ar,I],best,I);room.append(y[ar,best]-y[ar,I]);positive.append(x>x[ar,I,None])
  g=lambda nm,key:np.array([[r['streams'][j][h]['arms'][nm][key] for h in (0,1)] for r in rows])
  a=g('active','a');b=g('ordinary','a');s=g('active','total');t=g('ordinary','total');q=g('active','q');z=g('ordinary','q');mask=(q>=0)&(q<4)&(z<0);ag=v[ar[:,None],a]-base[:,None];bg=v[ar[:,None],b]-base[:,None];actual=(1-s/B)*ag-(1-t/B)*bg;pred=np.array([[r['streams'][j][h]['forecast_opt'] for h in (0,1)] for r in rows]);one=np.ones(N);sm=sum(mask.flatten());ds=ag-bg
  outs[k]=dict(optimistic_48_tape_max_vs_incumbent=estimate(diff.max(1),one),cross_half_pick_vs_incumbent=estimate(np.mean(room,0),one),same_candidate_beats_incumbent_both_halves=int((positive[0]&positive[1]).any(1).sum()),active_vs_incumbent=estimate(ag,np.ones_like(ag)),ordinary_vs_incumbent=estimate(bg,np.ones_like(bg)),short_vs_direct=dict(returns=int(sm),distinct_roots=int(len(set(idx[mask.any(1)]))),forecast_area_advantage=estimate(pred,mask),realized_area_advantage=estimate(actual,mask),forecast_minus_realized=estimate(pred-actual,mask),extra_steps=estimate(s-t,mask),future_net=estimate(ds,mask),final_action_changed=int((mask&(a!=b)).sum()),future_help_tie_hurt=[int((mask&flag).sum()) for flag in (ds>0,ds==0,ds<0)]))
 wr(W/'decision_room.json',dict(cases=N,roots=M,source=dig(Path(__file__)),inputs=dig(o/'read.json'),status='descriptive-post-readout; no model or method selection',by_law=outs));print(enc(outs))
if __name__=='__main__':main()

