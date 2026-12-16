from world437 import HOME,Path,rd,wr,dig,enc,np,gzip,json,D,V,EFFECT,WAIT,SW,PR,Q,LAGS,ED,Counter
from field437 import BR
from actor437 import mode
def lg(x):return np.log(np.maximum(x,1e-18))
def calc(r):
 c=np.asarray(r['held']);sg=EFFECT[c];vals=np.concatenate([np.zeros((48,1,2),int),D[c]],axis=1);U=vals[:,:,0]-vals[:,:,1];mean=U.mean(0);out={};ex={}
 for nm in BR:
  x=r['locks'][nm];iq=x['q'];a=x['act'];v=x['nom'];j=np.arange(3)[None,:];hp=mean[v]
  g,l=vals[:,a].mean(0);b=dict(net=float(g-l),g=float(g),l=float(l),q=iq,mode=mode(iq),act=a,nom=v,paid=x['paid'],extra=x['extra'],paths=x['paths'],full_failed=x['full_failed'],full_own=x['full_own'],pos=int(hp>0),neg=int(hp<0),pos_keep=int(a!=0 and hp>0),neg_keep=int(a!=0 and hp<0),exp_good=int(V[x['confirm']]>0))
  if nm!='repeat':
   post=np.array(r['fo'][nm]);post2=np.array(x['p']);pre=np.array(r['before'] if nm!='ordinary' else r['prior']);ll=lambda p:-float(lg(p[j,sg]).mean());b.update(prior_loss=ll(pre),preconfirm_loss=ll(post),final_loss=ll(post2),diag_gain=ll(pre)-ll(post),update_abs=float(np.abs(post-pre).sum(1).mean()/2))
  if nm not in ('ordinary','repeat'):
   b['estimated_gain']=r['sc']['gain'][iq];b['estimated_ratio']=r['sc']['ratio'][iq]
   qt=r['qs'][str(iq)];p=np.asarray(qt['p']);h=np.asarray(qt['h']);cond=np.asarray(qt['when']);z=x['z']
   if nm=='alive_only' and iq<WAIT:
    p=np.r_[p[:3],p[3:6].sum()];cond=np.column_stack([cond[:,:3],cond[:,3:6].sum(1)]);z=min(3,z)
   hk=h*cond[:,z]/p[z];focus=qt['focus'];obs=sg[:,focus-1];nz=obs!=1;posth=r['fo'][nm][focus-1]
   np.testing.assert_allclose(h if nm=='masked' else hk,posth,atol=2e-9,rtol=2e-9)
   # The statement predicting a process reading conditional on a future hypothesis and the prospective belief update are the same probabilistic test.
   hypo=lg(cond[obs,z])-lg(p[z]);pair=lg(hk[obs[nz]]/(hk[0]+hk[2]))-lg(h[obs[nz]]/(h[0]+h[2]));goodTV=.5*abs(cond[0]-cond[2]).sum();b.update(focus_gain=float(hypo.mean()) if nm!='masked' else 0.,signal_gain=float(hypo.mean()),rare_n=int(nz.sum()),rare_i=float(pair.sum()),obs_logloss=float(-lg(p[z])),modals=int(cond[0].argmax()!=cond[2].argmax()),tv=float(goodTV),missed_mode=int(p.argmax()!=z),costhat=qt['steps'])
   if nm=='active':ex=dict(ticket=qt,z=z,p_pre=h.tolist(),p_post=hk.tolist(),held_focus=np.bincount(obs,minlength=3).tolist(),r=r['r'],d=r['d'],m=r['m'],contrast=cond[:,z].tolist(),source=r['source'],root=r['root'],held_totals=vals.sum(0).tolist())
  out[nm]=b
 ex['decisions']={n:[out[n]['q'],out[n]['nom'],r['locks'][n]['confirm'],out[n]['act'],out[n]['paid']] for n in BR}
 return dict(root=r['root'],out=out,example=ex,inform=int(np.any(mean[1:]!=0)),allflat=int(not vals.any()),m=r['m'])
def summarize(rows):
 roots,inv,ct=np.unique([r['root'] for r in rows],return_inverse=True,return_counts=True);draw=np.random.default_rng(437721).integers(len(roots),size=(3200,len(roots)));wt=np.array([1/ct[i] for i in inv])
 def ci(n,d=None):
  nn=np.bincount(inv,weights=wt*np.asarray(n),minlength=len(roots));dd=np.ones(len(roots)) if d is None else np.bincount(inv,weights=wt*np.asarray(d),minlength=len(roots))
  if dd.sum()==0:return None
  ns=nn[draw].sum(1);ds=dd[draw].sum(1);v=ns[ds>0]/ds[ds>0];return [float(nn.sum()/dd.sum()),*map(float,np.quantile(v,[.025,.975]))]
 def each(n,k):return np.array([r['out'][n][k] for r in rows])
 def H(n,k):return np.bincount(each(n,k),minlength=4).tolist()
 choices={};comp={};extra={};exs={};aa=each('active','act');a0=each('active','net');c0=each('active','paid');sub=np.array([r['inform'] for r in rows],bool);tags=np.array([r['out']['active']['mode'] for r in rows])
 for n in BR:
  z=dict(routes=dict(Counter(each(n,'mode').tolist())),queries=np.bincount(each(n,'q'),minlength=Q).tolist(),acts=H(n,'act'),noms=H(n,'nom'),total_paid=int(each(n,'paid').sum()),paths=int(each(n,'paths').sum()))
  for key in ('net','g','l','paid','extra','full_failed','full_own'):z[key]=ci(each(n,key))[0]
  for key in ('pos','neg','pos_keep','neg_keep'):z[key]=int(each(n,key).sum())
  if n!='repeat':
   for key in ('prior_loss','preconfirm_loss','final_loss','diag_gain','update_abs'):z[key]=ci(each(n,key))
  if n not in ('ordinary','repeat'):
   for key in ('signal_gain','focus_gain','tv','costhat','obs_logloss','estimated_gain','estimated_ratio'):z[key]=ci(each(n,key))
   z['signed_given_nonzero']=ci(each(n,'rare_i'),each(n,'rare_n'));z['hypotheses_distinct_modal']=int(each(n,'modals').sum());z['total_nonzero_held']=int(each(n,'rare_n').sum())
  choices[n]=z
  if n=='active':continue
  dn=a0-each(n,'net');steps=c0-each(n,'paid');actions=aa!=each(n,'act');qn=each('active','q')!=each(n,'q');nom=each('active','nom')!=each(n,'nom')
  b=dict(net=ci(dn),goal=ci(each('active','g')-each(n,'g')),harm=ci(each('active','l')-each(n,'l')),steps=ci(steps),net_on_nonflat=ci(dn*sub,sub),changed_act=int(actions.sum()),changed_nom=int(nom.sum()),changed_query=int(qn.sum()),changed_better_worse_flat=[int(np.sum(dn[actions]>1e-13)),int(np.sum(dn[actions]<-1e-13)),int(np.sum(abs(dn[actions])<1e-13))],cost_outcome=[[int(np.sum((np.sign(steps)==i)&(np.sign(np.round(dn,12))==j))) for j in (-1,0,1)] for i in (-1,0,1)])
  if n!='repeat':
   for key in ('preconfirm_loss','final_loss'):b[key+'_gain']=ci(each(n,key)-each('active',key))
  comp[n]=b
 for family in ('wait','switch','whole'):
  mask=tags==family; m=mask.astype(float);vn=each('active','net')-each('masked','net');di=aa!=each('masked','act');q=each('active','q')[mask]
  extra[family]=dict(n=int(mask.sum()),roots=len(set(r['root'] for r,v in zip(rows,mask) if v)),net_mask=ci(vn*m,m),signed_mask=ci((each('masked','preconfirm_loss')-each('active','preconfirm_loss'))*m,m),trial_steps=ci(each('active','extra')*m,m),probe_gain=ci(each('active','signal_gain')*m,m),rare_direction=ci(each('active','rare_i')*m,each('active','rare_n')*m),modals=int(each('active','modals')[mask].sum()),changed=int((di&mask).sum()),help_hurt=[int(np.sum(mask&(vn>1e-13))),int(np.sum(mask&(vn< -1e-13)))],lags=([int(np.sum(q//9==i)) for i in range(3)] if family=='wait' else None),sensor=(np.bincount(q%9,minlength=9).tolist() if family=='wait' else None))
 def sample(key,pred):
  xs=[r for r in rows if pred(r)]
  if xs:exs[key]=min(xs,key=lambda r:(r['root'],str(r['example']['source'])))['example']
 for nm in ('wait','switch','whole'):
  for lab,va in [('help',1),('hurt',-1)]:
   sample(nm+'_'+lab,lambda r:nm==r['out']['active']['mode'] and va*(r['out']['active']['net']-r['out']['masked']['net'])>1e-13)
 sample('signal_first',lambda r:r['out']['active']['mode']=='wait' and r['out']['active']['modals'] and r['out']['active']['signal_gain']>.02)
 alloc={}
 for member in ('uncosted','whole','random'):
  md=each('active','q')!=each(member,'q');v=each('active','net')-each(member,'net')
  alloc[member]=dict(different=int(md.sum()),difference_predicted_total=ci((each('active','estimated_gain')-each(member,'estimated_gain'))*md,md),difference_predicted_per_step=ci((each('active','estimated_ratio')-each(member,'estimated_ratio'))*md,md),actual_net=ci(v*md,md),actual_steps=ci((c0-each(member,'paid'))*md,md))
 return dict(n=len(rows),roots=len(roots),allocation=alloc,informative=int(sub.sum()),allflat=int(sum(r['allflat'] for r in rows)),choices=choices,comparisons=comp,by_active_route=extra,examples=exs,initial_nonlive=int(sum(r['m']%5==0 for r in rows)))
def main():
 o=HOME/'field';au=rd(o/'readback.json');results=[]
 for p in au['parts']:
  g=o/f"read_{p['i']}.json.gz";assert dig(g)==p['sha']
  with gzip.open(g,'rb') as f:results.extend(calc(x) for x in json.load(f))
 out=summarize(results);train=rd(HOME/'fit'/'trained.json');acq=rd(HOME/'experience'/'done.json');c=Counter();hc=Counter()
 for v in rd(o/'done.json')['workers']:c.update(v['counts'])
 for v in acq['workers']:hc.update(v['parts'][-1]['counts'])
 out.update(counts=c,hist_counts=hc,fit=train,bank=rd(HOME/'fit'/'ready.json'),calibration=rd(HOME/'fit'/'calibration.json'),audit=dig(o/'readback.json'));wr(HOME/'result.json',out)
if __name__=='__main__':main()

