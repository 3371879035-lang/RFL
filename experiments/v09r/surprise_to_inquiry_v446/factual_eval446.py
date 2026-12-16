"""Single-route learning readback and sealed transfer into already executed blind matches."""
from factual446 import covars,greedy,solve
from basis446 import BASE,V445,rd,wr,enc,dig,effect,B,np,gzip,json,hashlib,Counter,ProcessPoolExecutor
from gates446b import load as fieldload
from evaluate446 import RootMeans,roots
from audit441 import receipt

def recheck(i):
 o=BASE/'factual';lock=rd(o/'lock.json')['shards'][i];raw=o/f'raw_{i}.jsonl.gz';ch=o/f'choices_{i}.jsonl.gz'
 assert dig(raw)==lock['raw'] and dig(ch)==lock['choices'] and dig(o/f'stats_{i}.npz')==lock['stats']
 with gzip.open(ch,'rb') as f:rr=list(map(json.loads,f))
 idx=0;ct=Counter();n=0;A=np.zeros((11,11));bb=np.zeros(11);theta=np.zeros(11);D=[];obs_total=0
 with gzip.open(raw,'rb') as f:
  for line in f:
   k,v=json.loads(line)
   if k=='case':src=v;seals={};qs={};obs={};batch=[];ss=[]
   elif k=='source':ss.append([v[0],v[3]])
   elif k=='carry':assert [j[0] for j in ss]==list(range(2,9)) and sum(j[1] for j in ss)==v[1];ct['source_steps']+=v[1]
   elif k=='branch':branch=int(v);assert branch not in qs
   elif k=='choice':
    options,g0,g,pi,j,th,_,_=v;assert th==hashlib.sha256(theta.tobytes()).hexdigest() and j in options and g in options
    probs=np.zeros(3);probs[options]=.3/len(options);probs[g]+=.7;np.testing.assert_allclose(probs,pi);qs[branch]=(j,pi,g,g0);assert (branch,'first') in seals and (branch,'only_chosen') not in seals
   elif k=='nominate':
    nm,t,inc,can,mask,extra,level,codes=v;assert nm in ('first','only_chosen') and (branch,nm) not in seals
    if nm=='only_chosen':assert branch in qs and (qs[branch][0]!=0)==bool(level)
    pending=(nm,inc,can,extra,level)
   elif k=='keep':
    nm,z,whole,out=v;assert nm==pending[0] and out[2]==pending[2] and out[0] in (pending[1],pending[2]) and 0<=out[1]<=126
    seals[branch,nm]=(pending[1],out[0],out[1]);ct['steps_'+nm]+=out[1];pending=None
   elif k=='own_application':
    b,t,I,F,y0,y1,p=v;assert len(seals)==4 and (I,F)==seals[b,'only_chosen'][:2] and set(p['ctrl'])=={str(a) for a in (I,F)}
    assert t==p['t']==320+len(obs.get(b,[]))
    _,_,cost=receipt(p,src['r'],src['g']);ct['application_paths']+=len(p['ctrl']);ct['application_steps']+=cost(set((I,F)));y=[effect(p['ctrl'][str(z)]['bit'],p['ref']['bit'],src['g']) for z in (I,F)];assert y==[y0,y1];obs.setdefault(b,[]).append(y1-y0);obs_total+=1
   elif k=='factual_training_receipt':
    r=rr[idx];idx+=1;assert r==v and v['rt']==src['root'];b=v['branch'];assert qs[b][:]==(v['act'],v['pi'],v['g'],v['g0']);I,F,c=seals[b,'only_chosen'];assert [I,F,c]==[v['inc'],v['final'],v['bill']] and len(obs[b])==16
    mu=np.mean(obs[b]);H=mu-c/B*max(0.,mu);np.testing.assert_allclose([H,mu],[r['H'],r['mean_observed_gain']]);z=np.asarray(r['Z']);batch.append((.5*np.outer(z,z),.5*z*(H-r['base'])));D.append(r)
   elif k=='end':
    assert v[0]==src['root'] and len(batch)==2 and all(len(vv)==16 for vv in obs.values())
    for a,b in batch:A+=a;bb+=b
    theta=solve(A,bb);np.testing.assert_allclose(theta,v[1],atol=1e-11);n+=1
 assert n==lock['n'] and idx==len(rr) and obs_total==32*n
 with np.load(o/f'stats_{i}.npz') as f:
  for k,v in [('A',A),('B',bb),('theta',theta)]:np.testing.assert_allclose(v,f[k],atol=1e-10)
 ct['cases']+=n;ct['application_tapes']+=obs_total
 return ct,D

def main():
 o=BASE/'factual';f=rd(o/'lock.json');st=rd(o/'start.json')
 with ProcessPoolExecutor(4) as ex:chk=list(ex.map(recheck,range(8)))
 ct=sum((v[0] for v in chk),Counter());rec=sum((v[1] for v in chk),[]);ft={x['rt'] for x in rec};pr=roots(BASE/'practice_valid')
 assert ct['application_steps']==f['ct']['own_application_steps'] and ct['application_paths']==f['ct']['control_paths'] and ct['source_steps']==f['ct']['source_steps']
 assert not ft&(pr|roots(V445/'practice_b')|roots(V445/'blind'))
 d=fieldload('blind',('rt','X','E','same','valid','inc','choice','route','first','y'));assert not ft&set(d['rt']);S=RootMeans(d['rt']);n=len(d['rt']);a=np.arange(n)[:,None];b=np.arange(2)[None,:]
 inc=d['first'][...,0];I=d['inc'][:,None];c1=d['first'][...,1];y=d['y'].mean(2);half=[d['y'][:,:,j::2].mean(2) for j in (0,1)];get=lambda i,m=y:m[a,b,i];y0=get(I);y1=get(inc);frozen=rd(BASE/'buyer'/'lock.json')['models']['full'];ks=('frozen','self','mislinked','ordinary');maps=np.array([4,8,9]);m={};act={};final={}
 for name,theta in zip(ks,(np.zeros(11),f['aligned'],f['wrong'],np.zeros(11))):
  if name=='ordinary':j=np.zeros_like(inc)
  else:
   j=np.empty_like(inc)
   for ii in range(n):
    for bb in (0,1):j[ii,bb]=greedy(np.asarray(theta),frozen,d['X'][ii,bb,:2],d['E'][ii,bb],d['same'][ii,bb,1],d['valid'][ii,bb])[0]
  z=d['route'][a,b,maps[j]]
  if name=='frozen':assert np.array_equal(j,d['choice'][...,0]) and np.array_equal(z,d['route'][...,0,:])
  val=get(z[...,0]);gain=val-y1;pay=z[...,1];assert np.max(c1+pay)<=256
  win1=np.logical_and(*[get(inc,v)>get(I,v) for v in half]);win2=np.logical_and(*[get(z[...,0],v)>get(I,v) for v in half])
  m[name]=dict(future_per1000=1000*val,paid_H_per1000=1000*(gain-pay/B*np.maximum(gain,0)),bill=pay,time_to_first_stable=np.where(win1,c1,np.where(win2,c1+pay,256)),budget_area_per1000=1000*(c1*y0+pay*y1+(256-c1-pay)*val)/256);act[name]=j;final[name]=z[...,0]
 cmp={}
 for l,r in [('self','frozen'),('self','mislinked'),('self','ordinary'),('frozen','ordinary'),('mislinked','frozen')]:
  dif=m[l]['future_per1000']-m[r]['future_per1000'];alter=final[l]!=final[r];cmp[l+'-'+r]=dict(paired_root_mean_ci={k:S.stat(v-m[r][k]) for k,v in m[l].items()},routes_changed=int((act[l]!=act[r]).sum()),programs_changed=int(alter.sum()),better_equal_worse_on_changed=[int((alter&v).sum()) for v in (dif>0,dif==0,dif<0)])
 dose=[]
 for part in range(4):
  rows=[r for _,ls in chk for r in ls if min(3,r['t']*4//(len(ls)//2))==part];dose.append(dict(n=len(rows),greedy_changed=sum(r['g0']!=r['g'] for r in rows),actually_explored_other_than_greedy=sum(r['act']!=r['g'] for r in rows),measured_nonzero=sum(r['H']!=0 for r in rows)))
 counter=np.array([[np.sum((act['frozen']==i)&(act['self']==j)) for j in range(3)] for i in range(3)])
 out=dict(description='Transfer of sealed single-route online updates onto executed live blind choices. Same holdout as main, not a second confirmation. Independent roots are weighted equally; bootstrap unit=root; intervals exploratory.',training_minutes=(f['utc']-st['utc'])/60,pretrain_and_blind_roots_disjoint=True,practice_roots=len(ft),practice_cases=ct['cases'],practice_actual_choices=len(rec),cost=ct,practice_dose_quartiles=dose,nonzero_gains=sum(r['H']!=0 for r in rec),selected_route_counts=[sum(r['act']==i for r in rec) for i in range(3)],training_feedback_moved=f['moved'],greedy_changed_before_next_trial=f['ct'].get('gate_changed_before_draw',0),blind_roots=len(S.u),blind_n=n,blind_visits=int(inc.size),routes={k:np.bincount(z.ravel(),minlength=3) for k,z in act.items()},flow_frozen_to_self=counter,comparisons=cmp)
 wr(BASE/'factual_eval.json',out);print(enc({k:out[k] for k in ('practice_roots','practice_actual_choices','training_minutes','nonzero_gains','routes','comparisons')}),flush=True)
if __name__=='__main__':main()

