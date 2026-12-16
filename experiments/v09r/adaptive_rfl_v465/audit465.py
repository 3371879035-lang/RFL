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
    for n in ('read','static','inherit','clear'):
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
def validation():
 m=rd('voi_model.json');cal=rd('voi_check.json')
 fits=[];sse=np.zeros(2)
 for t in (0,1):
  tr=[r for r in m['rows'] if r['reachable'] and r['t']==t];v=np.array([x['g'] for x in tr]);y=np.array([x['y'] for x in tr]);coef=float(np.clip((v@y+.0001)/(v@v+.0001),0,2));assert abs(coef-m['slopes'][t])<1e-12
  test=[r for r in cal if r['reachable'] and r['t']==t];g=np.array([r['g'] for r in test]);y=np.array([r['y'] for r in test])
  fits.append(dict(n=len(test),bias=float((coef*g-y).mean()) if len(y) else None,estimated=float((coef*g).mean()) if len(y) else None,actual=float(y.mean()) if len(y) else None))
  sse+=np.array([sum((g-y)**2),sum((coef*g-y)**2)])
 passed=all(r['n']>=32 and abs(r['bias'])<=.012 for r in fits) and sse[1]<=sse[0]
 return dict(slopes=m['slopes'],stages=fits,sse=[float(x) for x in sse],passed=bool(passed))

def rawcheck(raw):
 a,b=raw['bits'];d=b.bit_count()-a.bit_count();h=raw['heat_difference_at_plus2']
 assert raw['symbol']==(1+int(np.sign(d)))*3+(0 if not h else 1 if h<0 else 2)
 assert len(raw['steps'])==2 and max(raw['steps'])<=14

def extra(split):
 counters=Counter();m=rd('model.json')
 for part in rd(split+'_seal.json')['parts']:
  rows=rd(part['name']+'.json')['rows']
  ev=[json.loads(line)[1:] for line in (D/(part['name']+'.jsonl')).read_text(encoding='utf8').splitlines()]
  ptr=0
  for r in rows:
   assert sorted(r['map'])==list(range(len(m['rules']))) and sorted(r['qmap'])==list(range(len(m['Q'])))
   if r.get('admission_bit')==3:counters['admission_cap_without_failure']+=1
   if split=='formal_flow':
    assert r['map'][r['arms']['fixed']['dec']]==m['fixed']
    cache={(t,q):v for t,q,v in r['receipts']}
    for raw in cache.values():rawcheck(raw)
    for t,p in enumerate(r['plans']):
     assert ev[ptr]==['orders',[r['root'],r['e'],t,p]];ptr+=1
     for n,pl in p.items():
      if pl['buy']:
       h=r['arms'][n]['reads'][t];assert h['q']==pl['q'] and h['y']==cache[t,r['qmap'][h['q']]]['symbol']
    for t,(aa,bits) in enumerate(r['arms']['ordinary']['practice']):
     assert len(set(aa))==len(bits)==2 and ev[ptr]==['ordinary',[r['root'],r['e'],t,aa]];ptr+=1
   else:
    for h in r['rounds']:
     for raw in h['raw'].values():rawcheck(raw)
     for dr,de in h['donor'].values():
      counters['shuffles']+=1;counters['same_root']+=int(dr==r['root']);counters['self']+=int((dr,de)==(r['root'],r['e']))
  if split=='formal_flow':assert ptr==len(ev)
 return dict(counters)
def result():
 from analysis465 import causal,streams
 auditlock('lock.json');assert rd('formal_open.json')['lock']==sha('lock.json')
 roots=rd('manifest.json')['roots'];flat=[r for rr in roots.values() for r in rr]
 assert len(flat)==len(set(flat)) and min(flat)>1510*10**12+159
 assert set(roots['train'])=={r for r,e in rd('model.json')['ids']} and set(roots['voi_fit'])=={r['root'] for r in rd('voi_model.json')['rows']} and set(roots['voi_check'])=={r['root'] for r in rd('voi_check.json')}
 assert {r['root'] for r in rd('wiring.json')}==set(roots['wire']) and all(all(r[k] for k in ['oracle_equal','handle_test','shared','invisible']) for r in rd('wiring.json'))
 c=causal(check('formal_causal'));s=streams(check('formal_flow'))
 return dict(causal=c,stream=s,calibration=validation(),causal_audit=extra('formal_causal'),stream_audit=extra('formal_flow'),formal_pass=c['passed'] and s['passed'])
if __name__=='__main__':
 report=rd('RESULTS.json');assert result()==report['audit']
 for n,v in report['files'].items():assert sha(n)==report['hashes'][n] and rd(n)==v
 for n,h in report['journal_hashes'].items():assert sha(n)==h
 print('Independent full audit matched; formal_pass =',report['audit']['formal_pass'])
