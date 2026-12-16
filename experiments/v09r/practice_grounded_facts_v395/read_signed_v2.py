"""Independent physical-order check of B's error and D's prospective repair; no simulator or model fitting."""
from read_react395 import check
from ports395 import *
from concurrent.futures import ProcessPoolExecutor
import argparse
def score(arg):
 r,i,C,correct=arg;d0=r/str(i);o=defaultdict(Counter);examples={};absmax=0.
 if correct:history=check((r,i,C))
 else:history=js(r/'readout'/(str(i)+'.json'))
 def add(label,**kw):o[label].update(kw)
 for j in range(C['blind_panels']):
  d=d0/f'{j:03}_blind';G=js(d/'complete_reaction_plans.json')['generation'];R=js(d/'received_then_committed.json');A=js(d/'whole_policy_realizations.json');S=js(d/'ordinary_service.json');Z=arr(d/'public_before.npz')
  for k in K:
   P=arr(d/(k+'_forecast_before_terminal.npz'));B=arr(d/(k+'_plan_before_first_action.npz'));rec=R[k];cc=rec['final_commands_before_outcome'];base=S[k];key=str(G);prior=B[key+'_pi'];tab=B[key+'_process_value'];cmd=cc['live'];ci=rec['actual_code'][key];rr=rec['prefix']
   for h,re in enumerate(A[k]):
    b=base[h]['prior']['bit'];g=int(Z[k+'_g'][h]);a={int(n):v['bit'] for n,v in re['branches'].items()};natural=rr[h]['natural'];root=re['root'];assert base[h]['root']==root==rr[h]['root'];y={n:uof(b,v,g) for n,v in a.items()}
    if natural<0:continue
    real=np.array([y[n]-y[natural] for n in range(4)]);nm=['live','open'];gain_vec=np.array([uof(t//16,t%4,g)-uof(t//16,(t//4)%4,g) for t in range(64)],float);z=np.array([P[key0+'_pt'][h]@gain_vec for key0 in nm]);observed=np.array([tab[h,ci[h]],prior[h]@tab[h]]);diff=float(np.max(np.abs(observed-(1 if correct else -1)*z)));assert diff<3e-6,(k,root,diff);absmax=max(absmax,diff);pd={};rv={}
    for slot,s in enumerate(nm):
     # Use original committed float32 tensors for argmax; expectation check above uses external independent physical utility.
     raw=observed[slot] if correct else -observed[slot]
     pd[s]=int(raw.argmax()) if raw.max()>0 else natural
     rv[s]=int(raw.argmin()) if raw.min()<0 else natural
     assert cc[s][h]==(pd[s] if correct else rv[s])
     if correct:assert cc['reversed_'+s][h]==rv[s]
     dd=y[pd[s]]-y[rv[s]];add(k+'/'+s,n=1,changed=int(pd[s]!=rv[s]),helps=int(dd>0),harms=int(dd<0),net=dd,fixed_vs_natural=int(real[pd[s]]),reversed_vs_natural=int(real[rv[s]]),actual_nonzero_labels=int((real!=0).sum()),correct_sign_on_nonzero=int(((real!=0)&(np.sign(raw)==np.sign(real))).sum()),real_options=len(a))
    dd_live=y[pd['live']]-y[pd['open']];add(k+'/fixed_live_minus_open',n=1,changed=int(pd['live']!=pd['open']),helps=int(dd_live>0),harms=int(dd_live<0),net=dd_live)
    dd=y[pd['live']]-y[rv['live']];tag=k+('/help' if dd>0 else '/harm')
    if dd and tag not in examples:examples[tag]=dict(source=i,panel=j,root=root,history=k,goal=g,reference_bits=b,natural=natural,actual_bits=a,real_advantage=real.tolist(),candidate_advantages=z[0].tolist(),chose_correct=pd['live'],chose_reversed=rv['live'],observed_code=ci[h],observed_request4=rr[h]['executed4'],sensor=rr[h]['obs5'])
 return dict(source=i,signed=o,examples=examples,max_error=absmax,full=history if correct else {})
def main():
 pp=argparse.ArgumentParser();pp.add_argument('--wire',action='store_true');pp.add_argument('--historical',action='store_true');v=pp.parse_args();correct=not v.historical;r=ROOT/(('signed' if correct else 'react')+('_wire1' if v.wire else '1'));assert js(r/'exit.json')['complete'];C=js(r/'start.json')['cfg'];d=r/'sign_readout_v2';d.mkdir();o=defaultdict(Counter);q=defaultdict(lambda:defaultdict(Counter));se=Counter();ex={};absmax=0.
 with ProcessPoolExecutor(max_workers=min(4,len(C['sources']))) as pool:
  for z in pool.map(score,[(r,i,C,correct) for i in C['sources']]):
   put(d/(str(z['source'])+'.json'),z);absmax=max(absmax,z['max_error'])
   for k,n in z['signed'].items():o[k].update(n)
   for k,x in z['examples'].items():ex.setdefault(k,x)
   if correct:
    for sec,m in z['full']['metrics'].items():
     for k,n in m.items():q[sec][k].update(n)
    se.update(z['full']['cost'])
 put(d/'all.json',dict(signed=o,metrics=dict(q),cost=se,examples=ex,max_disagreement_with_external_utility=absmax))
if __name__=='__main__':main()
