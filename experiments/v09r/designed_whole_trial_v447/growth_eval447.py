"""Locked-dose supplement: independent deployment checks, resampling complete source roots."""
from report447 import read,Cluster
from world447 import ROOT,rd,wr,dig,enc,np,Counter,time
from policy447 import YV
import json,gzip
A={'prior':9,'new_experience':4,'old_replay':12,'two_natural':2,'ignore_same_paid':6,'natural_only':1}
def field_rows():
 d=read('long_blind',('rt','I','inc','V','F','g','C1','C2','Y','action','price','cA','cN','d','sA','sN','first_action','p0','pA','pN'));S=Cluster(d['rt']);N=len(d['rt']);a=np.arange(N)[:,None];b=np.arange(2)[None,:];M=d['Y'].mean(2);half=[d['Y'][:,:,i::2].mean(2) for i in (0,1)];get=lambda act,mat=M:mat[a,b,act];out={};cont={};metrics={};flows={}
 for k,nm in enumerate(('反馈','普通补练')):
  inc,V,F,I,g=[d[x][...,k] for x in ('inc','V','F','I','g')];c1,c2=[d[x][...,k] for x in ('C1','C2')];Y0,Y1,Y2=[get(z) for z in (I,inc,F)];target=get(V)-get(inc);win=lambda act:(get(act,half[0])>get(I,half[0]))&(get(act,half[1])>get(I,half[1]))
  for label,j in A.items():
   D,R,c=[d[z][...,k,j] for z in ('d','action','price')];va=get(R);end=c1+c2+c;assert end.max()<=384 and np.array_equal(c,d['cA'][...,k,j]+d['cN'][...,k,j]);T=np.where(win(inc),c1,np.where(win(F),c1+c2,np.where(win(R),end,384)))
   v={'future_x1000':1000*va,'area384_x1000':1000*(Y0*c1+Y1*c2+Y2*c+va*(384-end))/384,'paid_steps':end,'first_better_capped_steps':T}
   key=nm+'/'+label;metrics[key]=v;mu=[d[l][...,k,j,:]@YV for l in ('p0','pA','pN')];out[key]=dict(eligible=int(g.sum()),designs=[int((g&(D==t)).sum()) for t in range(5)],different_from_entering=int((R!=F).sum()),prior_after_trial_after_normal_MSE_x1000=[S.stat(1000*(p-target)**2,g) for p in mu],means={l:S.stat(x) for l,x in v.items()})
  for other in ('prior','old_replay','two_natural','ignore_same_paid','natural_only'):
   key=nm+'/new_experience';ref=nm+'/'+other;v=metrics[key];z=metrics[ref];idx=A[other];j=A['new_experience'];changed=d['action'][...,k,idx]!=d['action'][...,k,j];dz=v['future_x1000']-z['future_x1000'];dd=g&(d['d'][...,k,j]!=d['d'][...,k,idx]);cont[key+' - '+ref]=dict(paired={l:S.stat(v[l]-z[l]) for l in v},different_design=int(dd.sum()),different_action=int(changed.sum()),better_equal_worse=[int((changed&g0).sum()) for g0 in (dz>0,dz==0,dz<0)])
 for label,j in A.items():
  ka='反馈/'+label;kb='普通补练/'+label;cont[ka+' - '+kb]=dict(paired={l:S.stat(v-metrics[kb][l]) for l,v in metrics[ka].items()})
 return dict(roots=len(set(d['rt'])),cases=N,arms=out,contrasts=cont)
def main():
 phase=['practice','trial','long_practice','blind','long_blind'];sets=[]
 for ph in phase:
  o=ROOT/ph;u=set();R=rd(o/'done.json')
  for s in R['shards']:
   p=o/('data_%d.npz'%s['i']);assert s['npz']==dig(p)
   with np.load(p) as f:u.update(map(int,f['rt']))
  sets.append(u)
 assert not any(x&y for i,x in enumerate(sets) for y in sets[i+1:]);model_names=['learned_model','extended_model','replay_model'];locks=[rd(ROOT/n/'lock.json') for n in model_names]
 for name,lock in zip(model_names,locks):
  assert dig(ROOT/name/'model.pt')==lock['sha'] and dig(ROOT/name/'processing.npz')==lock['processing']
 for k in ['training_rows_per_epoch','updates_per_epoch','scheduled_epochs','common_validation_roots','common_validation_rows']:assert locks[1][k]==locks[2][k],k
 for ph in ('long_practice','long_blind','extended_model','replay_model'):
  st=rd(ROOT/ph/'start.json');assert all(dig(ROOT/f)==sha for f,sha in {**st.get('source',{}),**st.get('files',{})}.items())
 rawcount=Counter();T0=ROOT/'long_practice';E=rd(T0/'done.json');st=rd(T0/'start.json');F=ROOT/'long_blind';G=rd(F/'done.json');fs=rd(F/'start.json')
 assert locks[0]['utc']<=st['utc']<E['utc']<=min(rd(ROOT/n/'start.json')['utc'] for n in model_names[1:]) and max(lock['utc'] for lock in locks[1:])<=fs['utc']<G['utc']
 # Compare every finalized real decision/price and every returned ordinary opportunity to the tables, with chronology. Do not rerun environment or networks.
 for sh in G['shards']:
  i=sh['i'];rp=F/('raw_%d.jsonl.gz'%i);assert dig(rp)==sh['raw']
  with np.load(F/('data_%d.npz'%i)) as ff:mem={z:ff[z] for z in ('rt','action','price','Y','d','g','goal')}
  with gzip.open(rp,'rb') as ff:
   ix=-1
   for line in ff:
    if not line.startswith((b'["case",',b'["pre447",',b'["extra447",',b'["before_natural447",',b'["natural447",',b'["sealed447",',b'["future447",',b'["end",')):continue
    t,u=json.loads(line)
    if t=='case':ix+=1;root=u['root'];goal=u['g'];assert root==mem['rt'][ix];pre=set();chosen={};paid={};await_nat=set();natural=set();sealed=set();ft=[0,0]
    elif t=='pre447':
     b,k,ds,sg,bsg=u;assert not any(paid.values()) and (b,k) not in pre and ds==mem['d'][ix,b,k].tolist();pre.add((b,k));chosen[b,k]={z for z in ds if z>=0};paid[b,k]=set()
    elif t=='extra447':
     b,k,d,p=u;assert len(pre)==4 and d in chosen[b,k] and d not in paid[b,k];paid[b,k].add(d);rawcount['purchased_pairs']+=1
    elif t=='before_natural447':
     b,k,_=u;assert paid[b,k]==chosen[b,k] and (b,k) not in natural;await_nat.add((b,k))
    elif t=='natural447':
     b,k,p=u;assert (b,k) in await_nat and (b,k) not in natural and p['t']==70;natural.add((b,k));rawcount['normal_rechecks']+=1
    elif t=='sealed447':
     b,k,act,price,mid=u;assert (not mem['g'][ix,b,k] or (b,k) in natural) and act==mem['action'][ix,b,k].tolist() and price==mem['price'][ix,b,k].tolist();sealed.add((b,k));rawcount['sealed_decisions']+=len(act)
    elif t=='future447':
     from world447 import effect
     b,p=u;assert len(sealed)==4 and p['t']==410+ft[b];y=[effect(p['ctrl'][str(v)]['bit'],p['ref']['bit'],goal) for v in range(4)];assert y==mem['Y'][ix,b,ft[b]].tolist();ft[b]+=1;rawcount['ordinary_future_tapes']+=1
    elif t=='end':assert u==root and ft==[48,48]
   assert ix+1==sh['n']
 x=read('long_practice',('rt','d','best','pi','sa','ca','cn'));counts=sum((Counter(s['ct']) for s in E['shards']),Counter());pr=np.full(x['pi'].shape,.06);pr[np.arange(len(pr)),x['best']]+=.7;assert np.allclose(pr,x['pi'])
 z=field_rows();z.update(models={n:{k:v for k,v in l.items() if k in ('best_epoch','temperature','seconds','common_validation_roots','n','training_rows_per_epoch','updates_per_epoch','scheduled_epochs','nparam','sha')} for n,l in zip(model_names,locks)},minutes=(E['utc']-st['utc'])/60,blind_minutes=(G['utc']-fs['utc'])/60,new_purchases=len(x['d']),new_roots=len(set(x['rt'])),designs=np.bincount(x['d'],minlength=5),preferred=np.bincount(x['best'],minlength=5),nonzero=int((x['sa']!=0).sum()),paid_pair_steps=int((x['ca']+x['cn']).sum()),actual_counts=counts,audit=dict(independent_sets=[len(v) for v in sets],shared_roots=0,field_chronology_and_raw=rawcount))
 wr(ROOT/'growth_result.json',z);print(enc({v:z[v] for v in ('roots','cases','minutes','new_purchases','preferred','audit')}))
if __name__=='__main__':main()
