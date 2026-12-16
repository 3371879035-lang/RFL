"""Was the next *executed* test different because of feedback, rather than how many visits? No simulator or parameter fit."""
import numpy as np,json,argparse
from pathlib import Path
from scipy.special import betainc,betaincinv
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
E=Path(__file__).resolve().parent
def js(p):return json.loads(p.read_text(encoding='utf8'))
def put(p,v):
 with p.open('x',encoding='utf8') as f:json.dump(v,f,allow_nan=False,separators=(',',':'))
def calc(pr,n,k,j,w,p):
 # Counts n always retained; only previously observed effect statistics are removed. Coupling common beta quantiles, not variable-length PRNG streams.
 scope=defaultdict(list)
 for ix,q in enumerate(pr):scope[(q['u'],q['v'])].append(ix)
 b=int(p['base']);legal=p['legal'];alt=np.flatnonzero(legal&(np.arange(4)!=b)).tolist() or [b];ops=[(int(u),v) for u in alt for v in range(4)];rng=p['rng'];real=[];null=[];U=[];exam=[];S=[];N=[]
 for op in ops:
  rows=scope[op];ev=np.array([pr[t]['ev'] for t in rows],float).reshape(-1,4);s=ev.sum(0);nf=len(ev);r=rng.beta(s+1,nf-s+3);real.append(float(r[:3].max()));uni=betainc(s+1,nf-s+3,r);assert np.isfinite(uni).all() and np.all((uni>0)&(uni<1));U.append(uni[:3]);S.append(s[:3]);N.append(nf);null.append(float(betaincinv(1+nf/4,3+nf*3/4,uni[:3]).max()))
 old=int(np.argmax(real));assert ops[old]==(w['u'],w['v']) and w['memory']==[pr[t]['root'] for t in scope[ops[old]][-3:]];ab=int(np.argmax(null));stat=Counter(asked=1,with_matching_witness=int(bool(scope[ops[old]])),changed_when_outcomes_removed=int(ab!=old),any_history=int(bool(pr)));xp=None;sensitive=0
 for oi,op in enumerate(ops):
  mem=scope[op];seen={}
  for ix in mem:seen.setdefault(tuple(pr[ix]['ev'][:3]),[0,ix])[0]+=1
  if not seen:continue
  feat=np.array(list(seen),float);u=U[oi];n0=N[oi];s=S[oi]-feat+.25;vals=betaincinv(1+s,3+n0-s,np.broadcast_to(u,s.shape)).max(1)
  for (key,(cnt,ix)),val in zip(seen.items(),vals):
   opt=list(real);opt[oi]=float(val);xx=int(np.argmax(opt));stat['relevant_leave_one_rows']+=cnt
   if xx!=old:
    stat['leave_one_changes']+=cnt;sensitive+=cnt
    if xp is None:xp=dict(prior=pr[ix]['rec'],other_action_without_this_effect=ops[xx],removed_option=op)
 stat['single_factual_row_can_change']=int(sensitive>0);return stat,dict(actual=ops[old],without_feedback=ops[ab],sampled_percentiles=[list(map(float,q)) for q in U],example=xp)
def source(arg):
 r,i,c,last=arg;d=r/str(i);stats=defaultdict(Counter);hist={'U':[],'T':[]};examples={};record=[]
 for j in range(last):
  loc=d/f'{j:03}_practice'
  if not (loc/'experienced_interventions.json').exists():continue
  E0=js(loc/'experienced_interventions.json');qs=js(loc/'questions_before_interventions.json');fall=js(loc/'own_first_attempts.json');draw=js(loc/'ordinary_practice_drawn_before_service.json')
  with np.load(loc/'public_before.npz') as zz:
   for k in ('U','T'):
    nm=k+'/directed';z=k+'_';real=E0[nm];cards=qs[nm][:len(real)];g=zz[z+'g'];schedule=draw[k]['schedule'];rng=np.random.default_rng(c['seed']+2111*i+521*j+59*(k=='T')+901);fail=[h for h in schedule if not fall[k][h]['directed']['bit']&int(g[h])];rng.random(len(fail));first=next(((card,m) for card,m in zip(cards,real) if card['failed_trigger']),None);sg=zz[z+'sig'];hs=hist[k][-420:]
    if first:
     card,m=first;h=card['h'];root=m['root'];assert fall[k][h]['directed']['id']==card['failure_id'];dist=((np.stack([q['sig'] for q in hs])-sg[h])**2).mean(1) if hs else [];nbr=np.argsort(dist,kind='stable')[:max(12,int(np.sqrt(len(hs))*2))];old=[hs[q] for q in nbr];cnt,ev=calc(old,len(hs),k,j,card,dict(base=zz[z+'base'][h],legal=zz[z+'legal'][h],rng=rng));actually_other=next((q for q in E0[k+'/practice'] if q['root']==root and (q['u'],q['v'])==tuple(ev['without_feedback'])),None);Y=m['Y'];stat=stats[k];stat.update(cnt);change=tuple(ev['actual'])!=tuple(ev['without_feedback'])
     if change and actually_other:
      ye=actually_other['Y'];assert Y[0]==ye[0];va=max(Y)-Y[0];vb=max(ye)-ye[0];stat.update(matched_other=1,matched_more=int(va>vb),matched_less=int(va<vb),matched_tie=int(va==vb))
     record.append([k,j,root,ev['actual'],ev['without_feedback'],cnt['single_factual_row_can_change'],bool(change and actually_other)])
     if ev['example'] and k not in examples:examples[k]=dict(source=i,wave=j,current_root=root,own_failure=fall[k][h]['directed'],expected=card['event_p'],actually_tried=ev['actual'],without_all_outcomes=ev['without_feedback'],one_row_suffices=ev['example'],new_observed_bits=m['bits'],new_observed_Y=Y,second_action_verified=bool(actually_other and change))
    for m in real:
     h=m['h'];hist[k].append(dict(u=m['u'],v=m['v'],ev=m['effects'],sig=sg[h].copy(),root=m['root'],rec={p:m[p] for p in ('root','u','v','effects','bits','Y')}))
 return dict(source=i,counts=dict(stats),examples=examples,trace=record)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();r=E/('wire2' if a.wire else 'run1');c=js(r/'start.json')['cfg'];n=js(r/'practice_end.json')['waves'];o=r/'question_effects';o.mkdir();stats=defaultdict(Counter);ex={}
 with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as pool:
  for v in pool.map(source,[(r,i,c,n) for i in c['sources']]):
   put(o/(str(v['source'])+'.json'),v)
   for k,cc in v['counts'].items():stats[k].update(cc)
   for k,q in v['examples'].items():ex.setdefault(k,q)
 put(o/'summary.json',dict(first_paid_failure_question=stats,examples=ex,scope='one first actually paid failure-triggered question / discovery panel; visits, neighborhood, public state, ordinary failure and all draw percentiles held fixed; no claim alternative was tried unless matching record'))
if __name__=='__main__':main()

