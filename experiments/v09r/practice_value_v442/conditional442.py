from engine442 import *
def main():
 au=rd(V/'blind'/'audit.json');rs=rd(V/'result.json');ds=[]
 for s in rd(V/'blind'/'done.json')['shards']:
  with np.load(V/'blind'/f"data_{s['i']}.npz") as f:ds.append({k:f[k] for k in ('rt','inc','y','ac','sel','q','cost','model_scores','pieces','first','z','nom','mask')})
 d={k:np.concatenate([z[k] for z in ds]) for k in ds[0]};N=len(d['rt']);uid,iv,c=np.unique(d['rt'],return_inverse=True,return_counts=True);M=len(uid);rng=np.random.default_rng(4420739);boot=rng.integers(M,size=(2400,M));ar=np.arange(N)[:,None,None];br=np.arange(2)[None,:,None];rep=np.arange(2)[None,None,:];W=1/c[iv]
 def ci(x,mask=1):
  val=np.broadcast_to(x,(N,2,2));mask=np.broadcast_to(mask,val.shape);n=np.bincount(iv,weights=(val*mask).mean((1,2))*W);k=np.bincount(iv,weights=mask.mean((1,2))*W)
  if not k.sum():return None
  z=k[boot].sum(1);good=z>0;return [n.sum()/k.sum(),*np.quantile(n[boot].sum(1)[good]/z[good],[.025,.975])]
 a=d['ac'][...,:5,0];C=d['cost'][...,:5,0];Y=d['y'].mean(2);base=Y[np.arange(N)[:,None],np.arange(2)[None,:],d['inc'][:,None]];G=Y[np.arange(N)[:,None,None,None],np.arange(2)[None,:,None,None],a]-base[:,:,None,None];A=G*(1-C/B);r=d['sel'][...,0];assert (r<5).all();freq=np.stack([np.bincount(iv,weights=(r==k).mean((1,2))*W) for k in range(5)],-1);p=(freq.sum(0)-freq[iv])/(M-1);assert np.allclose(p.sum(1),1) and np.allclose(np.average(p,axis=0,weights=W),freq.mean(0))
 out=dict(root_balanced_route_frequencies=freq.mean(0))
 for name,vals in [('area',A),('future',G),('cost',C)]:
  actual=vals[ar,br,rep,r];null=(vals*p[:,None,None,:]).sum(-1);out[name]={s:ci(actual-null,1 if b==2 else br==b) for b,s in enumerate(('same','changed','balanced'))}
 # A timed gain can come from selecting a better action or from delaying deployment of a bad action. Do not conflate them.
 g=G[ar,br,rep,r];cc=C[ar,br,rep,r];gb=G[...,0];cash=(C[...,0]-cc)*gb/B;action=(1-cc/B)*(g-gb);assert np.allclose(action+cash,A[ar,br,rep,r]-A[...,0])
 mechanism={k:{s:ci(val,1 if b==2 else br==b) for b,s in enumerate(('same','changed','balanced'))} for k,val in [('whole_action_component',action),('timing_component',cash),('timing_when_default_worse',cash*(gb<0)),('timing_when_default_better',cash*(gb>0))]}
 # A128 does not itself penalize wasted trials when the independent task difference is zero.
 costtrade={}
 for method in ('ordinary','legacy','shuffle'):
  r2=d['sel'][...,METHODS.index(method)];gg=g-G[ar,br,rep,r2];dc=cc-C[ar,br,rep,r2];count=lambda q:int(q.sum())
  costtrade[method]=dict(equal_measured_net_more_steps=count((gg==0)&(dc>0)),equal_measured_net_fewer_steps=count((gg==0)&(dc<0)),equal_both=count((gg==0)&(dc==0)),whole_better_no_more_steps=count((gg>0)&(dc<=0)),whole_worse_no_fewer_steps=count((gg<0)&(dc>=0)),mean_net_difference=ci(gg),mean_steps_difference=ci(dc))
 # All four purchased probes, binned only by locked numeric prediction (not outcome).
 pre=d['model_scores'][...,0,:];tau=A[...,1:]-A[...,:1];tree=d['pieces'];rot=(a[...,1:]!=a[...,:1]);xx=pre.ravel();qts=np.quantile(xx,[.2,.4,.6,.8]);bins=np.searchsorted(qts,pre,side='left');order=[]
 for b in range(5):
  m=bins==b;den=m.mean(-1)
  def weighted(f):
   x=np.divide((f*m).mean(-1),den,out=np.zeros_like(den),where=den>0);return ci(x,den)
  order.append(dict(n=int(m.sum()),pred=weighted(pre),actual=weighted(tau),would_switch=weighted(rot),pred_switch=weighted(tree[...,0])))
 ex=None;ids=np.argwhere((r>0)&(a[ar,br,rep,r]!=a[...,0]))
 if len(ids):
  i,b,t=map(int,ids[0]);rr=int(r[i,b,t]);ex=dict(criterion='first in stored order; bought a short and final action differs vs ordinary; no selection by outcome',root=int(d['rt'][i]),branch=b,rep=t,carried=int(d['inc'][i]),first_ticket=d['first'][i,b,t],issued_short=int(d['q'][i,b,t,rr]),short_reading=int(d['z'][i,b,t,rr]),signed_tau=d['model_scores'][i,b,t,0,rr-1],signed_components=d['pieces'][i,b,t,rr-1],nominations=d['nom'][i,b,t,[0,rr]],decision_if_last_receipt_hidden=d['mask'][i,b,t,[0,rr]],retained=a[i,b,t,[0,rr]],bills=C[i,b,t,[0,rr]],independent_gain_vs_carry=G[i,b,t,[0,rr]])
 z=dict(utc=time.time(),root_count=M,scheduling='leave one root out; global marginal equal; no outcome used for assignment',matched=out,learned_minus_ordinary_decomposed=mechanism,physical_cost_with_ties=costtrade,forecast_bins=order,cutoffs=qts,first_example=ex,code=dig(Path(__file__)),spec=dig(V/'MATCH.md'));wr(V/'matching.json',z);print(enc(z),flush=True)
if __name__=='__main__':main()

