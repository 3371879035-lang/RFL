"""Post-readout mechanism diagnosis only; no model choice, refit or new rollouts."""
from engine442 import *
def main():
 s=rd(V/'result.json');ss=rd(V/'blind'/'done.json')['shards'];g=[]
 for v in ss:
  with np.load(V/'blind'/f"data_{v['i']}.npz") as f:g.append({k:f[k] for k in ('rt','inc','ac','nom','mask','cost','q','sel','y')})
 d={k:np.concatenate([r[k] for r in g]) for k in g[0]};N=len(d['rt']);rows=np.arange(N)[:,None,None,None];bb=np.arange(2)[None,:,None,None];ac=d['ac'][...,0];rr=d['sel'][...,0];good=rr>0;sel=np.eye(5,dtype=bool)[rr][...,1:];ch=ac[...,1:5]!=ac[...,0:1];nom=d['nom'][...,1:5]!=d['nom'][...,0:1];Y=d['y'];dy=[]
 for y in (Y.mean(2),Y[:,:,::2].mean(2),Y[:,:,1::2].mean(2)):
  v=y[rows,bb,ac];dy.append(v[...,1:5]-v[...,0:1])
 g0,g1,g2=dy;wins=g0>0;loss=g0<0
 def count(m):
  return dict(n=int(m.sum()),different_nom=int((nom&m).sum()),different_final=int((ch&m).sum()),measured_gain_equal_loss=[int((m&k).sum()) for k in (wins,g0==0,loss)],two_halves_same_sign_win_loss=[int((m&(g1>0)&(g2>0)).sum()),int((m&(g1<0)&(g2<0)).sum())])
 ret={'all_four':{},'shorts_chosen_by_learner':{}}
 for k,m in [('all_four',np.ones_like(ch)),('shorts_chosen_by_learner',sel)]:
  for n,c in [('all',np.ones_like(ch)),('same_nominee_same_future_confirmation',~nom),('different_nominee',nom),('same_nominee_different_retained',~nom&ch),('different_nominee_different_retained',nom&ch)]:ret[k][n]=count(m&c)
 ex=dict(returns=int(good.size),all_four_exactly_same_observed_future_as_ordinary=int((g0==0).all(-1).sum()),at_least_one_short_with_positive_vs_ordinary=int(wins.any(-1).sum()),some_short_better_in_both_halves=int(((g1>0)&(g2>0)).any(-1).sum()),learner_chose_better_in_both_halves=int(((g1>0)&(g2>0)&sel).any(-1).sum()),all_four_same_nominee_as_ordinary=int((~nom).all(-1).sum()),all_four_same_retained_as_ordinary=int((~ch).all(-1).sum()))
 out=dict(post_readout=True,scope='paired descriptive counts; future equal is only measured on 48 native tapes; two halves never used to choose',by_proposal=ret,return_opportunities=ex,inputs=dig(V/'result.json'),code=dig(Path(__file__)));wr(V/'where.json',out);print(enc(out))
if __name__=='__main__':main()

