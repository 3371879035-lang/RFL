"""Root-weighted prequential diagnosis. Under correlated U/T and repeated suffixes, no fictitious independent N."""
from pathlib import Path
from collections import Counter
import json,gzip,sys,numpy as np,csv
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def lines(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for l in f:yield json.loads(l)
def diff(v):
 a=np.array(v);return [float(a.mean()),int((a>1e-9).sum()),int((a< -1e-9).sum()),int((np.abs(a)<=1e-9).sum())]
def separate(r):
 o=r['label'];return 'supported' if o==r['s'] else ('opposite' if o in (1,3) else 'not_observed' if o==0 else 'no_change')
def summary(R):
 if not R:return {'n':0}
 roles=list(R[0]['gain']);rv={};st={};comp={};N=len(R)
 for n in roles:
  stage=[]
  for si in (0,1):
   X=[r['q'][si][n] for r in R];mas=np.array([not x['same_as_sentinel'] for x in X]);dt={a:np.mean([r[a] for r in X],0).tolist() for a in ('before','after')};dt.update(support=Counter(separate(x) for x in X),future_sign_rate=float(np.mean([r['held_rate'] for r in X])),forecast_p=float(np.mean([r['p'][r['s']] for r in X])),post_p=float(np.mean([r['post'][r['s']] for r in X])),transfer_n=int(mas.sum()),transfer_gain=(np.mean([np.asarray(v['tr0'])-np.asarray(v['tr1']) for v,m in zip(X,mas) if m],0).tolist() if mas.any() else None));stage.append(dt)
  rv[n]={'stage':stage,'value':float(np.mean([r['gain'][n] for r in R])),'vs_nochange':diff([r['gain'][n] for r in R]),'physical_different_to_original':sum(r['physical'][n] for r in R),'nm_differs_from_main':sum(r['nom'][n]!=r['nom']['verified'] for r in R),'kept_differs_from_main':sum(r['keep'][n]!=r['keep']['verified'] for r in R),'actual_differs_from_main':sum(r['vsverified'][n] for r in R),'steps':float(np.mean([r['steps'][n] for r in R])),'last_receipt_changed':sum(r['keep'][n]!=r['prekeep'][n] for r in R)}
  comp[n]={field:diff([r['q'][0]['verified']['after'][index]-r['q'][0][n]['after'][index] for r in R]) for index,field in enumerate(('first_binary_brier','first_four_brier'))};comp[n]['terminal_gain']=diff([r['gain']['verified']-r['gain'][n] for r in R])
 def different(x,y,z):return any(x[a]!=y[a] for a in z)
 def adaptation(rows):
  if not rows:return {'n':0}
  t=Counter()
  for r in rows:
   a=r['q'][1]['verified'];b=r['q'][1]['solo_scalar'];v=r['q'][0]['verified']
   t['second_scheme_diff_vs_scalars']+=a['j']!=b['j'];t['second_scheme_or_measure_diff_vs_scalars']+=different(a,b,'jc');t['second_claim_diff_vs_scalars']+=different(a,b,'jcs');t['second_physical_diff_vs_scalars']+=r['second_actual_vs_solo'];t['second_claim_diff_vs_pre_first']+=list(r['anticipate'])!=[a['j'],a['c'],a['s']];t['exact_same_as_first']+=not different(a,v,'jcs')
  return dict(n=len(rows),data=t)
 for ss in ('supported','opposite','no_change','not_observed'):st[ss]=adaptation([r for r in R if separate(r['q'][0]['verified'])==ss])
 identity=Counter();donors=Counter()
 for r in R:
  a=r['q'][0]['verified'];identity[f"{a['sensor']}@{a['tick']}"]+=1;b=r['q'][0]['other_history'];donors['covered']+=b['don'] is not None;donors['different']+=b['don'] is not None and b['used']!=a['label']
 return dict(n=N,role=rv,compare=comp,adaptation=adaptation(R),adaptation_by_receipt=st,issued=identity,donors=donors,beta=float(np.mean([r['beta'] for r in R])))
def main():
 inp=P/sys.argv[1];o=P/sys.argv[2];o.mkdir();A=j(inp/'audit.json');R=[v for v in lines(inp/'cases.jsonl.gz') if v['ph']=='blind'];N=[v for v in lines(inp/'episodes.jsonl.gz') if v['ph']=='blind'];s=summary(R);S=sorted(set(v['i'] for v in N))
 ss={str(i):summary([v for v in R if v['i']==i]) for i in S};tr={k:summary([v for v in R if v['k']==k]) for k in 'UT'};zero=summary([v for v in R if v['q'][0]['verified']['dy']==0]);matched=summary([v for v in R if v['q'][0]['other_history']['don'] is not None]);norm={name:np.mean([v['comp'][name][:2] for v in N],0).tolist() for name in N[0]['comp']}
 examples={}
 for tag,cond in [('opposite_then_changed',lambda v:separate(v['q'][0]['verified'])=='opposite' and v['q'][1]['verified']['j']!=v['q'][1]['solo_scalar']['j']),('helped',lambda v:v['gain']['verified']>v['gain']['same_scalar']),('hurt',lambda v:v['gain']['verified']<v['gain']['same_scalar'])]:
  a=next((v for v in R if cond(v)),None)
  if a:examples[tag]={k:a[k] for k in ('i','k','root','menu','gain','keep','confirm','nom','beta')};examples[tag]['verified_steps']=[x['verified'] for x in a['q']];examples[tag]['only_scalar_steps']=[x['solo_scalar'] for x in a['q']]
 out=dict(aggregate=s,sources=ss,track=tr,zero_terminal=zero,matched_donor=matched,normal=norm,elected=float(np.mean([v['gain'].get(v['elected'],0) for v in R])),audit=A)
 (o/'result.json').write_text(json.dumps(out,separators=(',',':')),encoding='utf8');(o/'examples.json').write_text(json.dumps(examples,indent=2),encoding='utf8')
 with (o/'source.csv').open('x',encoding='utf-8-sig',newline='') as f:
  wr=csv.writer(f);wr.writerow(['source','failed','Brier_verified','Brier_no_fact','Brier_other','second_program_changed','physical_second_changed','terminal_gain_vs_yoked','terminal_gain_vs_independent_scalar'])
  for i in S:
   v=ss[str(i)];wr.writerow([i,v['n'],*[v['role'][k]['stage'][0]['after'][0] for k in ('verified','same_scalar','other_history')],v['adaptation']['data']['second_scheme_diff_vs_scalars'],v['adaptation']['data']['second_physical_diff_vs_scalars'],v['compare']['same_scalar']['terminal_gain'][0],v['compare']['solo_scalar']['terminal_gain'][0]])
 print('failed',len(R),'first local Brier & terminal outcomes vs same scalar',s['compare']['same_scalar'],'adapt',s['adaptation'])
if __name__=='__main__':main()

