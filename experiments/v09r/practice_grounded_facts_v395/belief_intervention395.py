"""Counterfactual on calibration only, holding networks, invented questions, terminals and case counts fixed.
No new task, no held training. Reconstruct the factual controller first; compare purchased questions at the next practice and policies on the complete held menus.
"""
from ports395 import *
from belief395 import Belief,Net,events,stack
import argparse
from concurrent.futures import ProcessPoolExecutor
def reconstruct(D,limit,C,i,k,checkpoint):
 obj=object.__new__(Belief);obj.qs=checkpoint['qs'];obj.k=l=len(obj.qs);obj.local=checkpoint['local'];obj.mu,obj.sd=checkpoint['mu'],checkpoint['sd'];obj.mix={'aligned':checkpoint['mix']['aligned']};nets=[]
 for w,n in zip(checkpoint['net']['aligned'],(len(obj.local),len(obj.mu))):
  m=Net(n,l,'process');m.load_state_dict(w);nets.append(m.eval())
 obj.nets={'aligned':nets};fold=hashcode(D['root'],395631)%5;tr=np.flatnonzero(fold!=0);ca=np.flatnonzero(fold==0);rng=np.random.default_rng(C['seed']+433*i+17*(k=='T'))
 def cap(ids,n):
  if len(ids)<=n:return ids
  recent=ids[-min(n//3,len(ids)):];return np.r_[rng.choice(ids[:-len(recent)],size=n-len(recent),replace=False),recent]
 tr=cap(tr,C['fitcap']);ca=cap(ca,C['calcap']);X=(D['x'][ca]-obj.mu)/obj.sd;raw=obj.components('aligned',X);T=D['T'][ca];E=events(D['F'][ca],obj.qs);G=D['pair'][ca];bas,ep,cp=raw;eu=np.einsum('nmje,nmjet->nmjt',ep,cp);ii=np.arange(len(T));tp=bas[ii,:,T];pj=np.stack([ep[ii,:,j,E[:,j]] for j in range(l)],1);tjc=np.stack([eu[ii,:,j,T] for j in range(l)],1)
 def calc(Q,ids,prev=None):
  w0=stack(tp[ids],np.array([.5,.5]) if prev is None else prev[0],10 if prev is None else 28)
  we=np.stack([stack(Q[ids,j],np.array([.5,.5]) if prev is None else prev[1][j],10 if prev is None else 28) for j in range(l)])
  scores=np.c_[tp@w0,(tjc*we[None,:,:]).sum(2)]
  wk=stack(scores[ids],np.ones(l+1)/(l+1) if prev is None else prev[2],12 if prev is None else 32);return w0,we,wk
 def both(p):
  glob=calc(p,ii);return {-1:glob,**{int(g):calc(p,ii[G==g],glob) for g in np.unique(G)}}
 true=obj.mix['aligned'];sim=both(pj);dev=max(np.max(np.abs(a-b)) for g in true for a,b in zip(true[g],sim[g]));assert dev<1e-5,dev
 pj=pj.copy();pj[ca>=limit]=1/3;neutral=both(pj);return obj,true,neutral,dict(n=len(ca),new=int((ca>=limit).sum()),max_factual_reproduction_dev=float(dev),max_view_weight_change=float(max(np.max(np.abs(true[g][1]-neutral[g][1])) for g in true)))
def tickets(p,V,m,fails,C):
 order=m['schedule'];rd=m['draw'];old=m['choices']['aligned/ret'];prop=[]
 for h in order:
  ii=[j for j in V.of[h] if old[h] in V.pairs[j]]
  if ii and fails[h]['D']['failed']:
   j=max(ii,key=lambda t:p['question'][t].max());prop.append((float(np.max(p['question'][j])),rd[str(h)][1],h,j))
 N=min(C['paid'],len(order));plan=[(h,rd[str(h)][0],False) for h in order[:(N+3)//4]];seen={u[0] for u in plan}
 for _,_,h,j in sorted(prop,reverse=True):
  if len(plan)>=N:break
  if h not in seen:plan.append((h,j,True));seen.add(h)
 for h in order:
  if len(plan)>=N:break
  if h not in seen:plan.append((h,rd[str(h)][0],False));seen.add(h)
 return [(h,j,int(p['j'][j]),trigger) for h,j,trigger in plan]
def one(arg):
 r,i,C=arg;d0=r/str(i);end=js(r/'practice_end.json');waves=end['waves'];W=[int(x[0]) for x in end['marks'].values()];gens=sorted(set(((x+C['cycle']-1)//C['cycle'])*C['cycle'] for x in W if ((x+C['cycle']-1)//C['cycle'])*C['cycle']<waves));gens.append(10000+waves)
 L=js(LAST/'app1'/str(i)/'library.json');P={k:init394(i,k)['augmented'] for k in K};o=defaultdict(Counter);checks=[];ex={}
 for gen in gens:
  final=gen>10000;stop=waves if final else gen;checkpoint=torch.load(d0/f'fit_{gen:03}.pt',map_location='cpu',weights_only=False)
  for k in K:
   files=sorted(p for p in d0.glob('*_practice/'+k+'D_observed.npz') if int(p.parent.name.split('_')[0])<stop);old=arr(ROOT/'inherited_training'/(str(i)+k+'.npz'));new=[arr(p) for p in files];D={n:np.concatenate([old[n]]+[s[n] for s in new]) for n in KEYS};obj,factual,neutral,ch=reconstruct(D,len(old['T']),C,i,k,checkpoint[k+'D'+str(gen)]);checks.append(dict(history=k,generation=gen,**ch))
   panels=[d0/f'{j:03}_blind' for j in range(C['blind_panels'])] if final else [d0/f'{gen:03}_practice']
   for d in panels:
    mh=js(d/'submitted_before_service.json');m=mh['history'][k];V=View(pubz(arr(d/'public_before.npz'),k),L[k],P[k]);T=arr(d/(k+'_forecasts_before.npz'))
    def predict(mix):
     obj.mix['aligned']=mix;return obj.predict(V.x,V.v,V.g,V.r,True)['aligned']
    x=predict(factual);y=predict(neutral);xc=V.command(x['ds'])[0];yc=V.command(y['ds'])[0]
    assert np.allclose(x['question'],T['aligned_question'],atol=1e-6) and np.array_equal(xc,m['choices']['aligned/shadow']) and np.allclose(x['ds'],T['aligned_ds'],atol=4e-6)
    q=o[('blind/' if final else 'next/')+k];q.update(n=V.n,changed_requests=int((xc!=yc).sum()),pair_cases=len(V.r),changed_direction=int((np.sign(x['ds'])!=np.sign(y['ds'])).sum()),changed_chosen_question=int((x['j']!=y['j']).sum()))
    if not final:
     failure=js(d/'ordinary_first.json')[k];actual=js(d/'test_committed_before_intervention.json')[k+'/D'];expected=tickets(x,V,m,failure,C);repl=tickets(y,V,m,failure,C);T0=[(t['h'],t['at'],t['event_index'],t['trigger']) for t in actual];assert expected==T0
     pooled=set((h,j,z) for h,j,z,_ in repl);q.update(tickets=len(actual),different_tested_root_pair_question=sum((h,j,z) not in pooled for h,j,z,_ in expected),different_root=len({u[0] for u in expected}-{u[0] for u in repl}))
     for h,j,z,tr in expected:
      if tr and (h,j,z) not in pooled and 'discovery/'+k not in ex:
       ex['discovery/'+k]=dict(source=i,wave=gen,root=int(V.z['ids'][h]),actual=next(a for a in actual if a['h']==h),neutral=[list(q0) for q0 in repl if q0[0]==h],neutral_event=FN[obj.qs[y['j'][j]][0]],own_failure=failure[h]['D'])
    else:
     rows=js(d/'experienced_whole_programs.json')[k]
     for h in np.flatnonzero(xc!=yc):
      row=rows[h];g=V.z['g'][h];bt=row['ref']['bit'];a=row['actual'][str(xc[h])]['bit'];b=row['actual'][str(yc[h])]['bit'];delta=uof(bt,a,g)-uof(bt,b,g);q.update(helps=int(delta>0),harms=int(delta<0),net_observed=delta)
 return dict(source=i,checks=checks,metrics=o,examples=ex)
def main():
 p=argparse.ArgumentParser();p.add_argument('--wire',action='store_true');v=p.parse_args();r=ROOT/('wire1' if v.wire else 'run1');C=js(r/'start.json')['cfg'];d=r/'feedback_only_readout';d.mkdir();o=defaultdict(Counter);ch=[];examples={}
 with ProcessPoolExecutor(max_workers=min(3,len(C['sources']))) as pool:
  for q in pool.map(one,[(r,i,C) for i in C['sources']]):
   put(d/(str(q['source'])+'.json'),q);ch.extend(q['checks'])
   for k,v in q['metrics'].items():o[k].update(v)
   for k,v in q['examples'].items():examples.setdefault(k,v)
 put(d/'all.json',dict(metrics=o,checks=ch,examples=examples))
if __name__=='__main__':main()
