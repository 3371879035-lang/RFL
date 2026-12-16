from core534 import *
from pair534 import top_error,anchor_error
import torch
COND='11_gen'
import torch.nn as nn
import torch.nn.functional as F
torch.set_num_threads(1)
class Model(nn.Module):
 def __init__(self):
  super().__init__()
  def tower(n):return nn.Sequential(nn.Linear(n,144),nn.ReLU(),nn.Linear(144,144),nn.ReLU())
  self.ev=tower(WID);self.op=tower(X)
  self.query=nn.Linear(144,144);self.kv=nn.Linear(144,288)
  self.mix=nn.Sequential(nn.Linear(432,144),nn.ReLU(),nn.Linear(144,144),nn.ReLU(),nn.Linear(144,16))
 def branch(self,m,x):
  a=self.ev(m);b=self.op(x)
  k,v=self.kv(a).chunk(2,-1)
  dots=(self.query(b)@k.transpose(1,2))/12
  att=dots.masked_fill((m[:,:,41]==0)[:,None,:],-1e4).softmax(-1)
  # Train readout of the latest four public summary fields, not a forced attention weight.
  if self.training and getattr(self,'measure',False):self.readout=att@m[:,:,38:42]
  u=att@v
  features=self.mix[:4](torch.cat((u,b,u*b),-1))
  raw=F.linear(features[:,:,:128],self.mix[4].weight[:,:128],self.mix[4].bias)
  valid=(x[:,:,76:77]>0).float()
  def avg(v):return (v*valid).sum(1,keepdim=True)/valid.sum(1,keepdim=True)
  g=avg(raw[:,:,11:14]);mu=g[:,:,:1].sigmoid()
  d=raw[:,:,2:3].sigmoid();d=(d-avg(d))*valid
  alpha=torch.minimum(mu/(-d.amin(1,keepdim=True)).clamp(min=1e-6),(1-mu)/d.amax(1,keepdim=True).clamp(min=1e-6)).clamp(max=1.)
  escape=torch.logit(mu+d*alpha,eps=1.e-6)
  h=raw[:,:,9:11]
  return torch.cat([raw[:,:,:2],escape,raw[:,:,3:9],g[:,:,1:]+h-avg(h),raw[:,:,15:16]],2),raw[:,:,14:15]
 def forward(self,m,x,views=False):
  if self.short:
   m=m.clone();x=x.clone()
   m[:,:,42:CUT]=0;x[:,:,BASE:]=0
  ids=torch.arange(len(m))
  j=(m[:,:,41]>0).sum(1)-1
  on=((j>0)&(m[ids,j,-1]==m[ids,j-1,-1]))[:,None,None]
  sm=m.clone();sm[ids,j,42:CUT]=0
  sx=torch.cat((x[:,:,:BASE],x[:,:,X:]),-1)
  full,g=self.branch(m,x[:,:,:X]);summ,_=self.branch(sm,sx)
  out=torch.where(on,summ+g.sigmoid()*(full-summ),full)
  ps=summ[:,:,5:7].sigmoid()
  blend=ps+full[:,:,3:5].sigmoid()*(full[:,:,5:7].sigmoid()-ps)
  is_chain=(x[:,:,82]<0).any(1)[:,None,None]&on
  rh=torch.where(is_chain,torch.logit(blend,eps=1.e-7),out[:,:,5:7])
  out=torch.cat((out[:,:,:5],rh,out[:,:,7:]),-1)
  if views:return out,summ
  return out
def data(k):
 rows=[p for j in range(k+1) for b in raw('fit%d.pkl'%j) for p in b['pts']]
 # Both views have one target, not outcome differences between unrelated tapes
 n=len(rows);m=np.array([[p['pre'],p['post']] for p in rows])
 x=np.zeros((n,2,MAXQ,X+WIDTH),'f');t=np.zeros((n,MAXQ,11),'f');a=np.zeros_like(t);u=np.zeros((n,MAXQ,1),'f')
 for l,p in enumerate(rows):
  h=len(p['Q']);x[l,0,:h]=p['x'];x[l,1,:h]=p['xpost'];u[l,p['free']]=1
  y=p['y'];mask=y>=0
  t[l,:h,:9]=(y*mask).sum(0)/mask.sum(0).clip(1)
  a[l,:h,:9]=mask.mean(0)
  z=np.mean(p['losses'],0);ix=p['js']
  t[l,ix,9]=z[0]-z[:3];a[l,ix,9]=1
  if len(z)==5:t[l,ix[1:],10]=z[0]-z[3:];a[l,ix[1:],10]=1
 return [torch.from_numpy(v) for v in (m,x,t,a,u)]
snr=dict(direct=dict(weight=.2),pair=dict(weight=.2),relative=dict(reliability=1.),contrast=1.)
scale=torch.tensor([snr[key]['weight'] for key in ('direct','pair')])
def loss(raw,t,a,u,rfl,arm):
 COND='11_gen' if arm=='r' else '11_all'
 logits=raw[:,:,:,:9];b=t[:,None,:,:9].expand_as(logits);w=a[:,None,:,:9]
 abs_loss=(F.binary_cross_entropy_with_logits(logits,b,reduction='none')*w).sum((0,1,2))/(3*w.sum((0,1,2))).clamp(min=1)
 hv=raw[:,:,:,9:11]-t[:,None,:,9:];hw=a[:,None,:,9:]

 base=abs_loss.mean()+(((hv.square()*hw).sum((0,1,2))/(3*hw.sum((0,1,2))).clamp(min=1))*scale).mean()
 if not rfl:return base
 # Center residuals over untouched actions. No pseudo-label from different rolls.
 # Hinge uses read-before only as a comparator; it cannot reward degrading that view.
 e=logits.sigmoid()[:,:,:,2]-b[:,:,:,2];m=u[:,:,0];n=m.sum(1)
 ctr=(e*m[:,None,:]).sum(-1)/n[:,None]
 centered=((e-ctr[:,:,None]).square()*m[:,None,:]).sum(-1)/n[:,None]
 # order: pre, full, summary. Mean squared paired net rescue-harm
 # errors equal twice centered error (ordered distinct pairs).
 post=centered[:,1];summ=centered[:,2]
 pair=(2*n/(n-1)*post).mean()
 def improve(t):
  with torch.no_grad():ref=t[:,2].clone()
  return (t[:,1]+F.relu(t[:,1]-ref)).mean()
 pe=(logits[:,1].sigmoid()-t[:,:,:9]).square();pw=a[:,:,:9]*u
 process=(pe*pw).sum()/pw.sum().clamp(min=1)
 # Extra supervision for active corrections vs erroneous overrides: relative
 # to the untouched action ranked first by the summary, on identical tapes.
 sel=logits[:,2,:,2].masked_fill(m==0,-1e6).argmax(-1)
 e1=e[:,1]-e[:,1].gather(1,sel[:,None])
 correct=(((F.relu(-e1).square()+F.relu(e1).square())*m).sum(1)/n).mean()
 step=e[:,1]-e[:,2];step=step-(step*m).sum(1,keepdim=True)/n[:,None]
 shrink=((step.square()*m).sum(-1)/n).mean()
 vh=hv[:,:,:,0];mask=(a*u)[:,:,9];gap=((vh*mask[:,None,:]).sum(-1)/2)
 rel=(((vh-gap[:,:,None]).square()*mask[:,None,:]).sum(-1)/2)
 # Union of the live Summary and Full top-3 competitors. Penalize paired gain errors, not absolute ranking labels.
 order=logits[:,:,:,2].masked_fill(m[:,None,:]==0,-1e6)
 front=torch.zeros_like(m)
 for k in (1,2):front.scatter_(1,order[:,k].topk(3,-1).indices,1.)
 front=front*m
 mass=front.sum(1)
 ve=e[:,1]-(e[:,1]*front).sum(1,keepdim=True)/mass[:,None]
 contest=((ve.square()*front).sum(1)*2/(mass-1)).mean()
 # Pre already has absolute supervision. Add independent relative prior and
 # common-level Brier; only true untried actions compete for the top pair.
 prior=(2*n/(n-1)*centered[:,0]+ctr[:,0].square()).mean()
 pairs=top_error(logits[:,:2,:,2].sigmoid(),b[:,:2,:,2],(m>0)[:,None,:].expand(-1,2,-1))
 return (prior if COND!="00" else 0)+(pairs if COND.startswith("11") else 0)+base+contest+process+ctr.square().mean()+pair+improve(centered)+summ.mean()+correct+.25*shrink+.2*improve(rel)
def other(k):
 bids=[v for j in range(k+1) for z in raw('fit%d.pkl'%j) for v in z['paid']]
 def canvas(n):return np.zeros((n,16,WID),'f'),np.zeros((n,MAXQ,X+WIDTH),'f'),np.zeros((n,MAXQ),'f'),np.zeros((n,MAXQ),'f')
 m,x,y,w=canvas(len(bids))
 for i,p in enumerate(bids):
  m[i]=p['m'];x[i,:len(p['q'])]=p['x']
  v=np.mean(p['y'],0)
  y[i,p['idx']]=v[0]-v[1:];w[i,p['idx']]=1
 sup=[v for r,rows in raw('support.pkl') for v in rows]
 h,q,b,axes=canvas(len(sup))
 for i,(o,v,actions,axis,label) in enumerate(sup):
  z=State(0,[],None);z.observe((),o,False)
  if v:z.observe(actions[0][:1],v,False)
  h[i]=history(z.M,0);q[i]=z.query(actions,z.left);b[i]=label;axes[i]=axis
 return [torch.from_numpy(t) for t in (m,x,y,w,h,q,b,axes)]
def mixed():
 rows=[(g,t) for g,t in zip(raw('mix.plan'),raw('mix.grade'),strict=True) if t is not None]
 retrieval=[]
 for g,_ in rows:
  s=State(0,[],None);s.observe((),g['o'],False);s.observe(g['a'],g['v'],False)
  retrieval.append(s.query(g['q'][3::2],s.left))
 m,x,y=zip(*[(g['m'],g['x'],t[0]==3) for g,t in rows])
 y=np.array(y)
 bits=np.stack([t[0] for _,t in rows])
 hit=bits[:,:,:1]
 paired=np.stack([(~y[:,:,:1])&y,y[:,:,:1]&~y,
                   ((hit&1)>0)&((bits&1)==0),((hit&2)>0)&((bits&2)==0)],-1).mean(1)
 assert np.allclose(paired[:,:,0]-paired[:,:,1],y.mean(1)-y[:,:,:1].mean(1))
 # O=0, A partial, B partial, AB=3 imply the four path disagreements
 # on a single deterministic tape. mix.grade also records the checked masks.
 joint=((bits[:,:,1:2]==0)&np.isin(hit,[1,2])&np.isin(bits[:,:,2::2],[1,2])&(bits[:,:,3::2]==3))
 assert np.array_equal(joint,np.stack([t[2] for _,t in rows]))
 # Disjoint and directional. Only C compares outcomes, only D nominates.
 disc=joint[:,:16].any(1)
 repeat=joint[:,16:].any(1)
 C=y[:,16:]
 plus=(C[:,:,3::2]&~C[:,:,:1]).sum(1)
 minus=(~C[:,:,3::2]&C[:,:,:1]).sum(1)
 strict=disc&(plus>minus)
 confirm=C.mean(1)-C[:,:,:1].mean(1)
 if os.getenv('RUN_ARM')=='s' and not Path('split.pkl').exists():dump('split.pkl',dict(roots=[r['r'] for r,_ in rows],disc=disc,repeat=repeat,
      rescue=plus,harm=minus,positive=strict,relative=confirm))
 print('split D/positive/repeated positive',disc.sum(),strict.sum(),(strict&repeat).sum(),flush=True)
 print('observed joint events',int(joint.sum()),'roots',int(joint.any((1,2)).sum()),flush=True)
 # On every common tape the two discordant outcomes are mutually exclusive
 def net(a,b):return ((a&~b).mean(1)-(~a&b).mean(1)).astype('f')
 labels=[net(y,y[:,:,:1]),net(y[:,:,3::2],y[:,:,1:2]),net(y[:,:,3::2],y[:,:,2::2])]
 # Counterexamples nominated on one half, scored only on the other half.
 halves=(y[:,:,1].astype('f')-y[:,:,0].astype('f')).reshape(-1,2,16).mean(2)
 freq=(halves>0).mean()
 weights=1+.25*(halves>0)*np.sqrt((1-freq)/max(freq,1./halves.size))
 return [torch.from_numpy(np.array(v,dtype='f')) for v in [m,x,y.mean(1),*labels,halves,weights[:,::-1].copy(),paired,strict,confirm,retrieval]]
def anchored(model,items,idx,shared):
 m,x,truth,qa,abo,abb,parts,weights,paired,strict,confirm,retrieval=[z[idx] for z in items]
 full,summary=model(m,x,True)
 logits=full[:,:,2]
 p=logits.sigmoid();rel=p-p[:,:1];ab=p[:,3::2]
 # A-vs-O is an explicit contrast, not diluted by 7 near-duplicate B's.
 error=(rel-qa).square()
 rollback=((rel[:,1:2]-parts).square()*weights).sum()/weights.sum()
 contrasts=rollback+error[:,2::2].mean()+error[:,3::2].mean()
 contrasts+=(ab-p[:,1:2]-abo).square().mean()+(ab-p[:,2::2]-abb).square().mean()
 # Mixed menus condition the output semantics. No extra layers or parameters.
 # Channels 5,6 are separate rescue/break logits; 7,8 are timeliness/integrity losses.
 def preservation(out):
  pred=out[:,1:,5:9];tar=paired[:,1:]
  net=pred[:,:,0].sigmoid()-pred[:,:,1].sigmoid()
  gap=net-qa[:,1:]
  # Higher priority to the axis A actually restored, preserving both directions
  axes=m[:,1,38:40]
  ce=F.binary_cross_entropy_with_logits(pred,tar,reduction='none')
  risk=(ce[:,:,:2].mean()+.5*ce[:,:,2:].mean()+.5*(ce[:,:,2:]*axes[:,None,:]).sum(-1).mean())
  paired_err=(gap.square().mean()+(gap[:,2::2]-gap[:,1::2]).square().mean())
  # Absolute conditional event probability, not a factor in deployment scores.
  synergy=F.binary_cross_entropy_with_logits(out[:,3::2,11],strict)
  y=confirm[:,1:]
  margin=y[:,:,None]-y[:,None,:]
  advantage=net[:,:,None]-net[:,None,:]
  # Within a menu only: no rank supervision for ties or preference reversals.
  witnessed=torch.zeros_like(net)
  witnessed[:,2::2]=(strict>0).float()
  w=(margin>0).float()*witnessed[:,:,None]
  order=(w*F.relu(margin-advantage).square()).sum()/w.sum().clamp(min=1)
  return (anchor_error(net,qa[:,1:]) if COND.startswith("11") or model.arm!="r" else 0)+risk+paired_err+(order+.25*synergy if shared else 0.)
 alignment=0.
 if model.align:
  # Column 11 (physical output 15), no position hint on the retrieval call.
  support=model(m,retrieval)[:,:,11]
  alignment=.10*F.binary_cross_entropy_with_logits(support,truth[:,3::2])
 return alignment+contrasts+.25*F.binary_cross_entropy_with_logits(logits,truth)+preservation(full)+.5*preservation(summary)
def scope_arrays():
 # Position pairs on the training side only; score each with its normal first-action features.
 samples=raw('S.data')
 result=[]
 for M,Q,y in samples:
  # Code(q): src one-hot, dimension, interval, dst one-hot. Read actual
  # interval endpoints from the sealed program list, not clipped features.
  result.append((M,Q,y))
 del samples
 pool=[h['Q'] for h in raw('S.pool') if 'Q' in h]
 groups=[]
 for programs in pool:
  pairs={}
  for i,(a,) in enumerate(programs):
   pair=pairs.setdefault((a[0],a[4]),[[],[]])
   pair[int(a[2:4]!=(-100,100))].append(i)
  groups.append(list(pairs.values()))
 return result,groups
def scope_bce(model,training,rng):
 samples,groups=training
 mx=[];qx=[];yx=[]
 for idx in rng.integers(len(samples),size=12):
  g=groups[idx];m,x,y=samples[idx];ids=[]
  for j in rng.integers(len(g),size=8):
   for subset in g[j]:ids.append(subset[rng.integers(len(subset))])
  mx.append(m);qx.append(x[ids]);yx.append(y[ids])
 M,Q,Y=[torch.from_numpy(np.stack(a)) for a in (mx,qx,yx)]
 return F.binary_cross_entropy_with_logits(model(M,Q)[:,:,11],Y)
def local_scope_pair(model,training,rng):
 samples,groups=training
 mx=[];qx=[];yx=[]
 for idx in rng.integers(len(samples),size=12):
  g=groups[idx];m,x,y=samples[idx];ids=[]
  for j in rng.integers(len(g),size=8):
   local=g[j][1]
   a=int(rng.integers(len(local)));b=int(rng.integers(len(local)-1))
   ids.extend([local[a],local[b+(b>=a)]])
  mx.append(m);qx.append(x[ids]);yx.append(y[ids])
 M,Q,Y=[torch.from_numpy(np.stack(a)) for a in (mx,qx,yx)]
 residual=model(M,Q)[:,:,11].sigmoid()-Y
 return (residual[:,::2]-residual[:,1::2]).square().mean()
def loop_loss(model,scope,cases,rng):
 xs=[];ms=[];y=[]
 for i in rng.integers(len(cases),size=12):
  m,x,_=scope[0][i];ids,t=cases[i]
  xs.append(x[ids]);ms.append(m);y.append(t['rsd'.index(model.arm)])
 M,Q,Y=[torch.from_numpy(np.stack(a)) for a in (ms,xs,y)]
 s=model(M,Q)[:,:,11];e=s.sigmoid()-Y
 return F.binary_cross_entropy_with_logits(s,Y),(e-e.mean(1,keepdim=True)).square().mean()
def train(k,shared=False):
 if k==2:
  check('S.finish');batch=mixed();scope=scope_arrays();scope_rng=np.random.default_rng(519);scope_trace=[];local_rng=np.random.default_rng(519);cases=__import__("plant534").raw("L.data");loop_rng=np.random.default_rng(534);lt=[];use_pair=read('choice.json')['pair'];pair_trace=[]
 prefix='control_' if shared else ''
 bm,bx,by,bw,hm,hx,hy,axes=other(k)
 freq=torch.stack([(axes==j).sum() for j in (1,2)]).float()
 bal=(((axes>=0).sum()-freq)/freq.clamp(min=1)).sqrt()
 ratio=float((((axes==2)*hy).sum()/((axes==1)*hy).sum().clamp(min=1)).sqrt())
 mats=data(k);n=len(mats[0]);print('samples',n,flush=True)
 stats=[]
 for arm in [os.environ['RUN_ARM']]:
  seed=read('replica.json')['seed'];torch.manual_seed(seed);model=Model();model.arm=arm;model.align=(k==2);model.short=arm=='d';model.measure=False
  opt=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.01)
  rng=np.random.default_rng(903);updates=[400,800,1250][k]
  for step in range(updates):
   idx=rng.integers(n,size=32)
   m,x,t,a,u=[v[idx] for v in mats]
   model.measure=arm!='s'
   out,summ=model(m.flatten(0,1),x.flatten(0,1),True)
   raw=torch.cat([out.view(32,2,MAXQ,12),summ.view(32,2,MAXQ,12)[:,1:]],1)
   L=loss(raw,t,a,u,arm!='s',arm)
   if model.measure:
    last=(m[:,1,:,41]>0).sum(1)-1
    codes=m[torch.arange(len(m)),1,last,38:42]
    v=model.readout[1::2]
    recall=((v-codes[:,None]).square()*u).sum()/(4*u.sum())
    summary_error=(raw[:,2,:,2].sigmoid()-t[:,:,2]).square()
    L=L+.12*recall+(.5*summary_error*u[:,:,0]).sum()/u.sum()
    model.measure=False
   # Relative to the incumbent, pay attention to the most recent evidence
   # for that program, including mixed results. No policy threshold.
   matches=(m[:,1,:,:38]==x[:,1,0,None,38:76]).all(-1)&(m[:,1,:,41]>0)
   recent=matches.float()/(1+m[:,1,:,-1]*8)
   success=m[:,1,:,38]*m[:,1,:,39]
   wins=(recent*success).sum(1);miss=(recent*(1-success)).sum(1)
   importance=1+(wins+2*torch.minimum(wins,miss))/(1+wins+miss)
   err=raw[:,1,:,2].sigmoid()-t[:,:,2]
   L=L+.15*((err-err[:,:1]).square()*importance[:,None]*a[:,:,2]).sum()/a[:,:,2].sum()
   take=rng.integers(len(bm),size=16)
   pv=model(bm[take],bx[take])[:,:,10]
   costloss=(((pv-by[take]).square()*bw[take]).sum(1)/bw[take].sum(1)).mean()
   hit=rng.integers(len(hm),size=8)
   support=model(hm[hit],hx[hit])
   evidence=support[:,:,11]
   # A-only channels 5 and 6 otherwise used just for AB. Empirical inverse-frequency
   # weighting balances axis credit during training, never during candidate choice.
   label=axes[hit];mask=label>=0
   target=torch.stack((label==1,label==2),dim=-1).float()
   part=F.binary_cross_entropy_with_logits(support[:,:,5:7],target,pos_weight=bal,reduction='none')
   local=(part*mask[:,:,None]).sum()/(2*mask.sum().clamp(min=1))
   weights_y=torch.where((hy[hit]>0)&(label==1),ratio,1.)

   # binary support under 32 common futures (case-enriched); used as retrieval score, never a calibrated probability.
   opportunity=F.binary_cross_entropy_with_logits(evidence,hy[hit],weight=weights_y)
   pairs=hy[hit,:,None]*(1-hy[hit,None,:])*weights_y[:,:,None]
   rank=(F.softplus(evidence[:,None,:]-evidence[:,:,None])*pairs).sum()/pairs.sum().clamp(min=1)
   L=L+.06*rank+.12*costloss+.10*opportunity+.04*local
   if k==2:
    # Identical index schedule for both arms. No support factor in deployment value.
    L=L+anchored(model,batch,rng.integers(len(batch[0]),size=12),shared)
    bce=scope_bce(model,scope,scope_rng)
    chain,rel_err=loop_loss(model,scope,cases,loop_rng)
    L=L+.10*bce+.10*chain+rel_err
    lt.append((chain.item(),rel_err.item()))
    scope_trace.append(bce.item())
    if use_pair:
     extra=local_scope_pair(model,scope,local_rng)
     L=L+extra
     pair_trace.append(extra.item())
   opt.zero_grad();L.backward()
   if step==0:
    g=float(model.ev[0].weight.grad.norm());assert g>0
   nn.utils.clip_grad_norm_(model.parameters(),1.)
   opt.step()
   if step==int(.80*updates):opt.param_groups[0]['lr']=.00025
  with torch.no_grad():
   weights={a:t.numpy().copy() for a,t in model.state_dict().items()}
   ref=weights # cross-arm equality recomputed after joining
   model.eval()
   if model.short:
    m=m.clone();x=x.clone();m[...,42:CUT]=0;x[...,BASE:]=0
   count=int((x[0,1,:,76]>0).sum())
   gap=float(abs(head(weights,m[0,1].numpy(),x[0,1,:count].numpy())-model(m[:1,1],x[:1,1])[0,:count].numpy()).max())
   unscaled=gap
   xx=x[0,1,:count].numpy();mm=m[0,1].numpy()
   y=head(weights,mm,xx)
   v=model(m[:1,1],x[:1,1,:count])[0].numpy()
   output_gap=max(abs(prob(y[:,:9])-prob(v[:,:9])).max(),abs(y[:,9:]-v[:,9:]).max())
   if k==2:
    sm,sx=batch[:2]
    if model.short:
     sm=sm.clone();sx=sx.clone();sm[...,42:CUT]=0;sx[...,BASE:]=0
    refmix=model(sm[:16],sx[:16])[:,:,5:7].sigmoid().numpy()
    deployed=np.stack([prob(head(weights,r.numpy(),u.numpy())[:,5:7]) for r,u in zip(sm[:16],sx[:16])])
    mixed_gap=float(abs(refmix-deployed).max())
    assert mixed_gap<1e-5
   model.double()
   double=head({j:v.astype('d') for j,v in weights.items()},mm.astype('d'),xx.astype('d'))
   gap=float(abs(double-model(m[:1,1].double(),x[:1,1,:count].double())[0].numpy()).max())
   assert gap<.0001 and output_gap<.00001
   eq=sum((ref[a]==v).sum().item() for a,v in weights.items())
   row=dict(arm=arm,align=model.align,params=sum(z.numel() for z in model.parameters()),updates=updates,seed=seed,n=n,gradient=g,identical=eq,gap=gap,raw32gap=unscaled,prob_cost_gap=float(output_gap),loss=L.item())
   if k==2:row.update(loop_steps=len(lt),loop_loss=np.mean(lt,0).tolist(),loop_menus=len(cases),mixed_gap=mixed_gap,scope_bce=float(np.mean(scope_trace)),local_steps=len(pair_trace),local_mse=float(np.mean(pair_trace)) if pair_trace else None,scope_steps=len(scope_trace),scope_weight=.10)
   print(row,flush=True);stats.append(row)
   name=(prefix if shared or k<2 else 'base_')+arm+str(k)+'.npz'
   if Path(name).exists():
    old=np.load(name)
    assert all(np.array_equal(v,old[j]) for j,v in weights.items())
    continue
   np.savez(name,**weights,temp=np.float32(1))
 put(arm+'_train%d.json'%k,stats[0])
if __name__=='__main__':train(int(sys.argv[1]),len(sys.argv)>2)
