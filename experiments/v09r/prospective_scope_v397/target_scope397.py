"""Post-B grouped diagnostic; only actions and outcomes actually observed. Default and alternative are always on the SAME earlier path."""
import json,gzip,numpy as np
from collections import defaultdict,Counter
from pathlib import Path
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_text(encoding='utf8'))
def u(B,c,g):return -1 if B&~c else int(bool(c&~B&g))
def encode(x,n=4):return (np.arange(n)==int(x)).astype(float)
def feat(o):
 if o['o5'] is None:return np.zeros(1+20+8)
 return np.r_[1,o['o4'],o['o5'],encode(o['did']),encode(o['nat'])]
def fit(x,y,xt):
 m=x.mean(0);sd=np.sqrt(((x-m)**2).mean(0)+.04);v=(x-m)/sd;return y.mean()+((xt-m)/sd)@np.linalg.solve(v.T@v+30*np.eye(x.shape[1]),v.T@(y-y.mean()))
def metrics(p,y):return dict(n=len(y),mse_sum=float(((p-y)**2).sum()),adopt=int((p>0).sum()),true_possible=int((y>0).sum()),help=int(((p>0)&(y>0)).sum()),harm=int(((p>0)&(y<0)).sum()),actual_net=float(y[p>0].sum()))
def main():
 r=P/'second2';assert j(r/'exit.json')['complete'] and (r/'readout_v2c/all.json').is_file();spec=j(P/'target_diagnostic_contract.json');C=j(r/'start.json')['cfg'];out=r/'target_scope_grouped';out.mkdir();groups=defaultdict(list)
 for i in C['sources']:
  for t in range(C['windows']):
   d=r/str(i)/f'{t:03}_practice';o=j(d/'new_questions_before_untried_action.json');s=j(d/'physically_observed_first_facts.json');a=j(d/'untried_source_results.json');w=j(d/'witness_outcomes_and_learning.json')['events'];receipts={}
   with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
    for l in f:
     if l.startswith('["receipt",'):
      _,k,h,v,me=json.loads(l);receipts[k,h,v]=me
   for k in ('U','T'):
    with np.load(d/(k+'_before.npz')) as q:
     for O,S,A,W in zip(o[k],s[k],a[k],w[k]):
      if not O['proposed']:continue
      tag=O['proposed']['random'];e,act=map(int,tag.split(':'));h,wt=O['h'],O['w'];b=int(q['b'][wt]);g=int(q['g'][wt]);es=q['pre'][h,e];ew=q['pre'][wt,e];pb=float(ew[act]-ew[5]);ps=float(es[act]-es[5]);early=np.r_[pb,ps,ew,es,q['p0'][wt,e],encode(e),encode(act),encode(b),encode(g),int(b==e)]
      sr,wr=receipts[k,h,e],receipts[k,wt,e];S0=feat(sr);W0=feat(wr);motion=np.r_[W0,W0-S0,float(wr['did']==e),float(wr['nat']==sr['nat']),float(wr['did']==sr['did'])]
      B,Cs,Zs=S['B']['bit'],S['first'][f'{e}:5']['bit'],A['random']['bit'];ds=u(B,Zs,g)-u(B,Cs,g);fact=np.r_[ds,encode(Cs),encode(Zs^Cs),encode(B)];wb=W['B']['bit'];wc=W['actual'][f'{e}:5']['bit'];wy=W['actual'][tag]['bit'];dy=u(wb,wy,g)-u(wb,wc,g);equal=wr['o5'] is None or act==wr['nat']
      if equal:assert dy==0
      groups[k].append(dict(i=i,e=e,a=act,feat=early,loc=motion,fact=fact,src=ps,tar=pb,same=equal,target_y=dy))
 sums={};bys={};ls={}
 for k,rows in groups.items():
  n=len(rows);ix=np.arange(n);domain=np.array([z['i'] for z in rows]);a=np.array([z['a'] for z in rows]);x0=np.array([z['feat'] for z in rows]);loc=np.array([z['loc'] for z in rows]);facts=np.array([z['fact'] for z in rows]);ps=np.array([z['src'] for z in rows]);tw=np.array([z['tar'] for z in rows]);identity=np.array([z['same'] for z in rows]);y=np.array([z['target_y'] for z in rows],float);x1=np.c_[x0,loc];wrong=ix.copy()
  for i in C['sources']:
   for v in range(4):
    ids=ix[(domain==i)&(a==v)]
    if len(ids):wrong[ids]=np.roll(ids,1)
  def plus(f):
   d=f[:,0];return np.c_[x1,f,(d-ps)[:,None]*loc,d*tw]
  data={s:np.zeros(n) for s in ('zero','pre','receipt','receipt_and_source','receipt_wrong_source')};ys={}
  for i in C['sources']:
   tr=domain!=i;te=~tr;ys[i]={}
   for s,X in [('pre',x0),('receipt',x1),('receipt_and_source',plus(facts)),('receipt_wrong_source',plus(facts[wrong]))]:
    p=fit(X[tr],y[tr],X[te]);p=np.where(identity[te],0,p) if s!='pre' else p;data[s][te]=p
   for s,p in data.items():ys[i][s]=metrics(p[te],y[te])
  sums[k]={s:metrics(p,y) for s,p in data.items()};bys[k]=ys;ls[k]=dict(queries=n,known_identical=int(identity.sum()),sham_source_block_stays=int((wrong==ix).sum()),local_source_not_global=True)
  np.savez_compressed(out/(k+'_held_predictions.npz'),source=domain,target_actual=y,early=np.array([z['e'] for z in rows]),a=a,same_action=identity,**data)
 (out/'all.json').write_text(json.dumps(dict(form='post-result interpretation; no fourth live study or independent overall trial',counts=ls,metrics=sums,per_source=bys),indent=2),encoding='utf8')
if __name__=='__main__':main()
