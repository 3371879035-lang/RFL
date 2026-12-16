"""File-only audit. No environment/learner/driver imports. Rebuild both families from raw decisions & new tapes."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import json,hashlib,math,sys
import numpy as np
from scipy.stats import t
D=Path(__file__).resolve().parent
def read(f):return json.loads((D/f).read_bytes())
def sha(f):return hashlib.sha256((D/f).read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode('utf8')).hexdigest()
def manifest(f):
 z=read(f)
 for p,h in z['files'].items():assert sha(p)==h,(f,p)
 return z
def index(z,start,n,offset=0):assert [a['root'] for a in z]==list(range(start*10**12+offset,start*10**12+offset+n))
def pos(b):return np.array([bool(b&2),bool(b&1),b==3],dtype=float)
def U(b):return float(pos(b)@[.25,.25,.5])
def repaired(a,b):
 return bool(a['bit']==0 and b['bit'] in (1,2) and a['loss'][int(b['bit']==1)] is not None)
def interval(rows,k):
 a=np.asarray(rows,dtype=float);x,y=a.T;num=float(sum(x));den=float(sum(y));n=len(y);effective=int(sum(y>0))
 v=num/den if den else None
 out=dict(point=v,lo=None,hi=None,den=den,num=num,n=n,supported_roots=effective,passed=False)
 if effective<2:return out
 se=float(np.std(x-v*y,ddof=1)/math.sqrt(n)/np.mean(y))
 half=se*float(t.ppf(1-.05/(2*k),n-1));out.update(lo=v-half,hi=v+half,passed=v-half>0,se=se)
 return out
def confirm_dev(k):
 groups=read(f'probe{k}.json');index(groups,1930,96,k*96);dir=Counter();early=0;local=lc=nloc=changed=0;fr=[]
 for group in groups:
  pre=group['pre'];f=pre['first'];has=False;effect=False;diffs=0
  if f['pg']:
   p=f['pg'][0];dir[f'{p[0]}->{p[3]}']+=1;early+=f['pointer']<10
  assert len(group['rows'])==4
  for j,row in enumerate(group['rows']):
   assert row['pre']==digest(pre) and row['k']==j
   yes=repaired(row['old'],row['tested']);diff=row['second']['true']['pg']!=row['second']['shuffle']['pg'];nloc+=yes;has|=yes;effect|=yes and diff;diffs+=diff
  local+=has;lc+=effect;changed+=diffs;fr.append(diffs/4)
 modal=max(dir.values())/sum(dir.values());lb=float(np.mean(fr)-t.ppf(.95,95)*np.std(fr,ddof=1)/math.sqrt(96));out=read(f'gate{k}.json')
 assert (local,lc,nloc,changed,dict(dir),early)==(out['local_roots'],out['local_changed_roots'],out['local_receipts'],out['changed_receipts'],out['directions'],out['early'])
 assert abs(lb-out['disagreement_lower'])<1e-12 and (local>=8 and lc>=4 and lb>.1 and modal<=.85 and early>=20)==out['passed']
 return out
def chain_hit(q,x,first):
 if not x:return []
 assert len(first)==1 and len(q)==2 and q[:1]==first and len(x)==4 and q[1]!=q[0]
 out=[]
 for z in x:
  o,p,b,u=z['bits'];h=z['hits'];ev=z['events'][0]
  hit=bool(o==0 and p in (1,2) and ev[int(p==1)]!=3 and b!=3 and u==3 and len(h)==2 and all(h) and h[1][0]<h[0][0])
  assert hit==z['hit'];out.append(hit)
 return out
def prior(reference,sub):
 bs=[b for z in reference if not sub or z['initial']!=3 for b in z['out']]
 return (1+sum(map(pos,bs)))/(2+len(bs))
def evidence(rows):
 return sum((np.r_[(pos(z['new'])-pos(z['old']))[:2],U(z['new'])-U(z['old'])] for z in rows),np.zeros(3))
NAMES=['brier_integrity','brier_timeliness','brier_both','verified_vs_sealed','verified_vs_shuffle','withdraw_local_BminusA','withdraw_policy_BminusA','benefit_after_B_withdraw']
def mechanism(m,g,ref,sub):
 frequency=prior(ref,sub);metrics={key:[] for key in NAMES};cnt=Counter();directions=Counter();brier=np.zeros((2,3));diag=Counter()
 for x,y in zip(m,g):
  fold=x['fold'];pre=fold['pre'];r=x['root'];assert y['root']==r==fold['root']
  if sub and pre['initial']['bit']==3:continue
  cnt['roots']+=1;prob=np.array(pre['first']['prob']);assert prob.shape==(3,) and np.all((0<=prob)&(prob<=1));p=pre['first']['pg'];assert p==x['transfer']['candidate']
  if p:directions[f'{p[0][0]}->{p[0][3]}']+=1
  assert len(y['forecast'])==len(fold['rows'])==len(y['arms'])==4
  truth=np.stack([pos(b) for b in y['forecast']]);err1=((truth-prob)**2).sum(0);err0=((truth-frequency)**2).sum(0);brier[0]+=err1;brier[1]+=err0
  for key,v in zip(NAMES[:3],err0-err1):metrics[key].append([v,4])
  total=0;hits=Counter()
  for j,(row,grade) in enumerate(zip(fold['rows'],y['arms'])):
   assert row['pre']==digest(pre) and row['k']==j and row['paired_steps']>0
   ok=repaired(row['old'],row['tested']);cnt['real_partial_trials']+=ok;total+=4*ok;cnt['paid_pair_steps']+=row['paired_steps'];cnt['purchased_trials']+=1
   cnt['changed_executable_vs_shuffle']+=row['second']['true']['pg']!=row['second']['shuffle']['pg']
   for arm,z in grade.items():
    q=row['second'][arm]['pg'];valid=len(p)==1 and len(q)==2 and q[:1]==p
    assert bool(z)==valid;out=chain_hit(q,z,p)
    if ok:
     hits[arm]+=sum(out);cnt['fresh_successes_'+arm]+=sum(out)
     cnt['append_attempts_'+arm]+=valid
  cnt['roots_with_local_repair']+=total>0
  for arm,key in zip(('sealed','shuffle'),NAMES[3:5]):metrics[key].append((hits['true']-hits[arm],total))
  tr=x['transfer'];source=tr['source'];claim=evidence(source)>0;assert claim.tolist()==tr['claims'];cnt['source_whole_claims']+=int(claim[2]);cnt['source_local_claims']+=int(sum(claim[:2]));ww=[]
  for j,(br,gr) in enumerate(zip(tr['branches'],y['transfer'])):
   ev=evidence([s for s in br['receipt'] if s['fired']]);wr=claim & (ev<0);assert wr.tolist()==br['dropped'];assert br['deploy']==(p if claim[2] and not wr[2] else [])
   assert len(gr)==16 and all(v[1]==(v[0] if br['deploy'] else v[2]) for v in gr)
   lab='B' if j else 'A';cnt[lab+'_local_revocations']+=int(sum(wr[:2]));cnt[lab+'_whole_revocations']+=int(wr[2]);ww.append(wr.astype(int))
   if j:
    gain=np.mean([U(v[1])-U(v[0]) for v in gr]);metrics[NAMES[7]].append((gain*wr[2],int(wr[2])))
    if any(wr[:2]) and claim[2]:
     diag['originally_deployed_roots_with_local_withdrawal']+=1;diag['actual_utility_difference_sum']+=gain
  diff=ww[1]-ww[0];metrics[NAMES[5]].append((sum(diff[:2]),2));metrics[NAMES[6]].append((diff[2],1))
 stat={k:interval(val,16) for k,val in metrics.items()};den=4*cnt['real_partial_trials'];n=cnt['roots']
 return dict(roots=n,metrics=stat,all_pass=all(v['passed'] for v in stat.values()),counts=dict(cnt),first_directions=dict(directions),prior=frequency.tolist(),brier_rfl=(brier[0]/(4*n)).tolist(),brier_frequency=(brier[1]/(4*n)).tolist(),fresh_verified_rate={arm:cnt['fresh_successes_'+arm]/den if den else None for arm in ('true','sealed','shuffle')},withdraw_local_actual_gain=(diag['actual_utility_difference_sum']/diag['originally_deployed_roots_with_local_withdrawal'] if diag['originally_deployed_roots_with_local_withdrawal'] else None),withdraw_local_actual_n=diag['originally_deployed_roots_with_local_withdrawal'])
def speed(m,g):
 keys=['restricted_steps','early_failures','same_error_per_opportunity'];data={k:[] for k in keys};sumarms=[]
 for _ in range(2):sumarms.append(dict(steps=0,early_failed=0,early_completed=0,recurrences=0,opportunities=0,reached=0,updates=0,physical_steps=0,checkpoint_success=[0]*8))
 for x,y in zip(m,g):
  assert x['root']==y['root'];base=x['arms'][0]['events'];assert base==x['arms'][1]['events'];vals=[]
  for h,(a,gr) in enumerate(zip(x['arms'],y['arms'])):
   assert a['root']==x['root'] and len(gr)==len(a['blocks'])==8
   sm=sumarms[h];sm['updates']+=a['gradient_updates'];success=[];nfail=0;num=den=0
   for j,(block,gs) in enumerate(zip(a['blocks'],gr)):
    assert sum(l for l,b in block['episodes'])==112 and all(0<l<=14 for l,b in block['episodes']);sm['physical_steps']+=112
    if j<2:
     bs=[b for l,b in block['episodes'] if b is not None];nfail+=sum(b!=3 for b in bs);sm['early_completed']+=len(bs)
    assert len(gs)==16;hits=sum(v[1]==3 for v in gs);success.append(hits>=8);sm['checkpoint_success'][j]+=hits
    if j>=4:
     for k,(_,_,oo,zz) in enumerate(gs):
      assert oo==y['arms'][0][j][k][2]
      for l,mask in enumerate((2,1)):
       if mask in base and oo[l]:den+=1;num+=zz[l]
   cp=next((j+1 for j in range(2,8) if all(success[j-2:j+1])),None);steps=112*(cp or 8);sm['reached']+=cp is not None;sm['steps']+=steps;sm['early_failed']+=nfail;sm['recurrences']+=num;sm['opportunities']+=den;vals.append((steps,nfail,num,den))
  a,b=vals;assert a[3]==b[3]
  for key,value in zip(keys,[(b[0]-a[0],1),(b[1]-a[1],1),(b[2]-a[2],a[3])]):data[key].append(value)
 out={k:interval(v,3) for k,v in data.items()};n=len(m)
 for sm in sumarms:
  sm.update(avg_steps=sm['steps']/n,avg_early_failures=sm['early_failed']/n,recurrence_rate=sm['recurrences']/sm['opportunities'],checkpoint_success_rate=[v/(16*n) for v in sm['checkpoint_success']])
 return dict(metrics=out,rfl=sumarms[0],ordinary=sumarms[1],all_pass=all(z['passed'] for z in out.values()))
def calculate():
 pre,lock,seal,op,end=[manifest(f) for f in ('pretrain.json','lock.json','seal.json','open.json','finish.json')];tr=read('final_training.json');timestamps=[pre['ns'],tr['start_ns'],tr['mid']['ns'],tr['end_ns'],lock['ns'],seal['ns'],op['ns'],end['ns']]
 assert all(a<b for a,b in zip(timestamps,timestamps[1:])) and tr['seconds']>=1800 and tr['mid']['seconds']>=900
 assert all((D/f).stat().st_mtime_ns<=seal['ns']+1000000 for f in ('speed_decisions.json','mech_decisions.json'))
 assert all((D/f).stat().st_mtime_ns>=op['ns']-1000000 for f in ('speed_grades.json','mech_grades.json'))
 assert tr['first']==1940*10**12 and tr['last']==tr['first']+tr['roots']-1 and tr['last']<=pre['splits']['train'][1]
 dev=[confirm_dev(i) for i in range(pre['dev']+1)];assert dev[-1]['passed'] and not any(z['passed'] for z in dev[:-1]);w=read('wiring.json');index(w,1910,4);assert all(v['identical'] and all(v['double_hits']) and len(set(v['pre']))==1 and v['sealed_null'] for v in w)
 ref=read('reference.json');index(ref,1970,256);m=read('mech_decisions.json');g=read('mech_grades.json');index(m,1950,384);index(g,1950,384);nat=mechanism(m,g,ref,False);sub=mechanism(m,g,ref,True)
 s=read('speed_decisions.json');sg=read('speed_grades.json');index(s,1960,128);index(sg,1960,128);sp=speed(s,sg)
 chosen=['pretrain.json','lock.json','seal.json','open.json','finish.json','mech_decisions.json','speed_decisions.json','mech_grades.json','speed_grades.json','reference.json','audit467.py','final_training.json']
 return dict(version=467,decision='FORMAL_COMPLETE',wiring=4,development=dev,short_training=[read(f'short{i}_training.json') for i in range(len(dev))],formal_training=tr,mechanism=dict(natural=nat,public_failure=sub,passed=nat['all_pass'] and sub['all_pass']),learning_speed=sp,audit=dict(hashes={k:sha(k) for k in chosen},utc=[datetime.fromtimestamp(v/1e9,timezone.utc).isoformat() for v in timestamps],formal_mechanism_roots=384,formal_speed_roots=128,seal_before_open=True))
if __name__=='__main__':
 obj=calculate()
 if '--write' in sys.argv:
  with (D/'RESULTS.json').open('x',encoding='utf8') as out:json.dump(obj,out,ensure_ascii=False,indent=2,allow_nan=False)
 if (D/'RESULTS.json').exists():assert obj==read('RESULTS.json')
 print(json.dumps(dict(complete=True,mechanism=obj['mechanism']['passed'],speed=obj['learning_speed']['all_pass'],attempts=len(obj['development']))))

