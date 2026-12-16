"""Independent scoring from pre-read commitments and physical outcome bits. No imports from learner/simulator."""
from pathlib import Path
import hashlib,json
from collections import Counter,defaultdict
import numpy as np
from scipy.stats import t as stud
D=Path(__file__).resolve().parent
def rd(n):return json.loads((D/n).read_bytes())
def sha(n):return hashlib.sha256((D/n).read_bytes()).hexdigest()
def dig(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def auditlock(n):
 l=rd(n)
 for name,h in l['files'].items():assert sha(name)==h,name
 for name,h in l['native'].items():assert hashlib.sha256((D.parents[2]/name).read_bytes()).hexdigest()==h,name
 return l
def check(split):
 seal=rd(split+'_seal.json');mark=rd(split+'_grades.json');assert mark['seal']==sha(split+'_seal.json') and seal['lock']==sha('lock.json' if split.startswith('formal') else 'stage1_freeze.json')
 manifest=rd('manifest.json')['roots'][split];result=[];seen=set()
 if split.startswith('formal'):
  f=rd('formal_open.json');assert f['seals']=={s:sha(s+'_seal.json') for s in ('formal_causal','formal_flow')}
 for part in seal['parts']:
  n=part['name'];assert sha(n+'.json')==part['commit'] and sha(n+'.jsonl')==part['log'] and mark['grades'][n]==sha(n+'_grade.json')
  c=rd(n+'.json');prev='';events=[]
  with (D/(n+'.jsonl')).open(encoding='utf8') as ff:
   for line in ff:
    z=json.loads(line);assert z[0]==prev;prev=dig(z);events.append(z[1:])
  assert prev==c['end'];g=rd(n+'_grade.json');assert g['seal']==mark['seal'] and len(g['rows'])==len(c['rows'])
  flow=split=='formal_flow';original={(r['root'],r['e']):r for r in c['rows']};ledger=Counter()
  if not flow:
   assert [v[0] for v in events]==['commit_round','receipts']*4
   for w0 in range(4):
    for k,pp,orders in events[2*w0][1]:
     ev=original[tuple(k)]['rounds'][w0%2];assert pp==ev['plans'] and orders==[ev['order'],ev['union']]
  for r,f in zip(c['rows'],g['rows']):
   key=(r['root'],r['e']);assert key not in seen and list(key)==f[:2];seen.add(key);bb=np.array(f[2]);assert bb.shape==(32,len(r['map'])) and np.all((bb>=0)&(bb<=3))
   U=(((bb&1)>0).astype(float)+((bb&2)>0)).mean(0)/2;u=U[r['map']];top=np.argsort(-u);best=int(top[0]) if u[top[0]]-u[top[1]]>1/16 else -1
   arms=r['arms'];aa={}
   if not flow:
    assert len(set(r['hashes']))==1 and arms['sealed']['dec']==r['rounds'][0]['plans']['read']['pre'] and not arms['sealed']['reads']
    if key[1]!='1':assert r['entry']==original[key[0],'1']['arms']['read']['mem'] and arms['clear']['old'] is None
    for idx,h in enumerate(r['rounds']):
     assert sorted(set(h['order'][n] for n in ('read','shuffled'))-{None})==h['union']
     for q in h['union']:
      dr,de=h['donor'][str(q)];assert q in original[dr,de]['rounds'][idx]['union']
      head=(idx,key[1]=='1',q);ledger[head+key]+=1;ledger[head+(dr,de)]-=1
     for n in ('read','shuffled','clear'):
      q=h['order'][n]
      if q is not None:
       assert r['qmap'][arms[n]['reads'][idx]['q']]==q
       src=original[tuple(h['donor'][str(q)])]['rounds'][idx] if n=='shuffled' else h
       assert arms[n]['reads'][idx]['y']==src['raw'][str(q)]['symbol']
    assert all(arms[n]['paid']==sum(len(h['union']) for h in r['rounds']) for n in ('read','sealed','shuffled'))
   else:
    assert arms['ordinary']['paid']==len(arms['ordinary']['practice'])==arms['read']['paid'] and arms['fixed']['paid']==0
    for n in ('read','static','clear'):
     assert arms[n]['paid']==len(arms[n]['reads'])
    assert all(h['weights']==[0,1,0] for h in arms['static']['reads'])
   for n,a in arms.items():
    wd=False
    for h in a.get('reads',[]):
     wd=wd or bool(a['active'] and h['p']<.5)
     assert wd==h['wd'] and (not wd or h['dec']!=a['old'][0])
    assert wd==a.get('wd',False)
    val=float(u[a['dec']]);aa[n]=dict(raw=val,net=val-.012*a['paid'],paid=a['paid'],sel=int(a['dec']==best),wd=int(wd))
   row=dict(r=key[0],e=key[1],arms=aa,top=best,block=part['name'])
   if not flow:
    pl=r['rounds'][0]['plans']['read'];q=r['rounds'][0]['order']['read']
    dst=pl['forecast'][r['rounds'][0]['raw'][str(q)]['symbol']] if q is not None else pl['pre']
    row['hits']=[int(dst!=pl['pre'] and arms[n]['dec']==dst) for n in ('read','shuffled')]
    claim=original[key[0],'1']['arms']['read']['mem']['claim'];row['stratum']='none' if not claim else 'inc' if r['map'][claim[0]]==r['inc'] else 'other'
    row['gain']=float(u[arms['read']['dec']]-u[claim[0]]) if aa['read']['wd'] else 0.
   result.append(row)
  assert not any(ledger.values())
 expected={(r,e) for r in manifest for e in (range(7) if split=='formal_flow' else ('1','A','B'))};assert seen==expected
 return result
NAMES=['direction','accuracy_vs_sealed','accuracy_vs_clear','net_vs_sealed','net_vs_clear','withdraw','gain_B','withdraw_inc','gain_inc','withdraw_other','gain_other']
def aggregates(rows):
 d={(r['r'],r['e']):r for r in rows};blocks=defaultdict(list)
 for r in sorted({k[0] for k in d}):
  one,A,B=[d[r,e] for e in ('1','A','B')];a=A['arms'];s=A['stratum'];wa=a['read']['wd'];wb=B['arms']['read']['wd'];dg=wb-wa
  num=[sum(h['hits'][0]-h['hits'][1] for h in (one,A,B))/3,*[a['read']['sel']-a[n]['sel'] for n in ('sealed','clear')],*[a['read']['net']-a[n]['net'] for n in ('sealed','clear')],dg,B['gain']]
  den=[1]*6+[wb]
  for k in ('inc','other'):num.extend([dg*(s==k),B['gain']*(s==k)]);den.extend([int(s==k),wb*(s==k)])
  blocks[A['block']].append([num,den])
 return np.array([np.sum(v,0) for v in blocks.values()],float)
def stats(arr):
 # Each independent panel contains eight roots, all its shuffle donors stay inside.
 n=len(arr);num,den=arr.sum(0);p=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
 resid=arr[:,0]-arr[:,1]*p
 se=resid.std(0,ddof=1)*np.sqrt(n)/np.where(den,den,1);lo=p-stud.ppf(1-.05/11,n-1)*se
 lo[(arr[:,1]>0).sum(0)<2]=np.nan
 passed=bool(p[0]>=.10 and min(lo[1:3])>-.05 and min(lo[3:5])>0 and p[5]>=.10 and p[6]>0 and min(den[[7,9]])>=32 and np.all(p[7:]>0))
 return p,lo,den,passed
def clean(z):return [float(x) if np.isfinite(x) else None for x in z]
def mech(rows):
 a=aggregates(rows);p,lo,den,ok=stats(a);A=[r for r in rows if r['e']=='A'];B=[r for r in rows if r['e']=='B']
 return dict(names=NAMES,points=clean(p),simultaneous_lower=clean(lo),den=den.tolist(),pass_formal_size_gates=ok,legacy_2A_10pp=bool(min(p[1:3])>=.1),
             hit_counts=np.sum([r['hits'] for r in rows],0).tolist(),strict_A={n:sum(x['arms'][n]['sel'] for x in A) for n in ('read','sealed','clear')},
             strata=dict(Counter(x['stratum'] for x in A)),withdraw_A=sum(x['arms']['read']['wd'] for x in A),withdraw_B=sum(x['arms']['read']['wd'] for x in B),B_gain_all=sum(x['gain'] for x in B)/len(B))
def validation():
 m=rd('voi_model.json');cal=rd('voi_check.json');assert sha('voi_model.json')==rd('stage1_freeze.json')['files']['voi_model.json']
 fits=[];sse=np.zeros(2)
 for t in (0,1):
  tr=[r for r in m['rows'] if r['reachable'] and r['t']==t];v=np.array([x['g'] for x in tr]);y=np.array([x['y'] for x in tr]);coef=float(np.clip((v@y+.0001)/(v@v+.0001),0,2));assert abs(coef-m['slopes'][t])<1e-12
  test=[r for r in cal if r['reachable'] and r['t']==t];g=np.array([r['g'] for r in test]);y=np.array([r['y'] for r in test])
  fits.append(dict(n=len(test),bias=float((coef*g-y).mean()) if len(y) else None,estimated=float((coef*g).mean()) if len(y) else None,actual=float(y.mean()) if len(y) else None))
  sse+=np.array([sum((g-y)**2),sum((coef*g-y)**2)])
 passed=all(r['n']>=32 and abs(r['bias'])<=.012 for r in fits) and sse[1]<=sse[0]
 return dict(slopes=m['slopes'],stages=fits,sse=[float(x) for x in sse],passed=bool(passed))
def gate():
 w=rd('wiring.json');assert len(w)==4 and all(r['oracle_equal'] and r['handle_test'] and r['invisible'] and r['shared'] for r in w)
 z=check('diagnosis');a=aggregates(z);rng=np.random.default_rng(464);idx=rng.integers(0,len(a),(4096,32))
 counts=joint=0
 for ix in idx:
  p,lo,den,ok=stats(a[ix]);counts+=int(min(den[[7,9]])>=32);joint+=int(ok)
 c=validation();gp=counts/len(idx);jp=joint/len(idx)
 return dict(diagnostic=mech(z),calibration=c,both_strata_32_probability=gp,projected_joint_pass=jp,draws=len(idx),go=bool(c['passed'] and gp>=.90 and jp>=.80))
def flowstats(rows):
 names=list(rows[0]['arms']);rs=sorted({r['r'] for r in rows});v=np.array([[[np.mean([x['arms'][n][k] for x in rows if x['r']==r]) for k in ('raw','net','paid')] for n in names] for r in rs])
 x=v[:,names.index('read'),1,None]-v[:,[names.index('ordinary'),names.index('fixed')],1];mu=x.mean(0);var=np.array([u.var(0,ddof=1)/len(u)/4 for u in np.array_split(x,2)]);df=var.sum(0)**2/(var**2/79).sum(0);lo=mu-stud.ppf(.975,df)*np.sqrt(var.sum(0))
 return dict(arms=names,cols=['raw','net','paid'],all=v.mean(0).tolist(),in_rate=v[:80].mean(0).tolist(),ood=v[80:].mean(0).tolist(),paired=mu.tolist(),simultaneous_lower=lo.tolist(),passed=bool(np.all(lo>0)))
def result():
 auditlock('stage1_freeze.json');g=gate();assert g==rd('stage1_gate.json')
 out=dict(stage1=g,formal_open=(D/'formal_open.json').exists())
 if g['go'] and out['formal_open']:
  auditlock('lock.json');out.update(causal=mech(check('formal_causal')),stream=flowstats(check('formal_flow')))
 if not g['go']:assert not any((D/n).exists() for n in ('lock.json','formal_open.json','formal_causal_seal.json','formal_flow_seal.json')) and not list(D.glob('formal_*.jsonl'))
 return out
if __name__=='__main__':
 v=result();assert v==rd('RESULTS.json')['audit'];print('Independent audit matched. Diagnostic go:',v['stage1']['go'],'formal opened:',v['formal_open'])

