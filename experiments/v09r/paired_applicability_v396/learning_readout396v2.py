"""Counterfactuals restricted to the completed observations: which trial is bought; which deployed choice changes after actually buying one pair. Reuses measured four-action menus, never invents an unbought terminal."""
from fork_model396v2 import restore_condition
from questions396 import *
from concurrent.futures import ProcessPoolExecutor
import argparse
RO=RLS
def calc_gain(q,oracle,nom,w):return oracle[np.arange(len(nom)),choice(np.einsum('nam,am->na',q['v'],w),nom)]
def info(p,w,v,nom,a):
 view=np.flatnonzero(nom!=a)
 if not len(view):return 0.
 y=np.einsum('nam,am->na',v,w);y[view,a]=-np.inf;adv=v[view,a]-y[view].max(1)[:,None];L=p[0].T[:,None,:]*p[1].T[None,:,:]*w[a];return float(np.maximum(0,L@adv.T).sum(axis=(0,1)).mean()-np.maximum(0,adv@w[a]).mean())
def data(r,i,C,waves):
 d0=r/str(i);cases={};by={};w0={}
 for k in K:
  lst=[];ys=[]
  for j in range(C['blind_panels']):
   d=d0/f'{j:03}_blind';q=arr(d/(k+'_issued.npz'));rs=js(d/'completed_programs.json')[k];ss=js(d/'ordinary.json')[k]
   for h,row in enumerate(rs):
    if q['nom'][h]<0:continue
    g=q['g'][h];b=ss[h]['ref']['bit'];arr0=[uof(b,row['actual'][str(a)]['bit'],g) for a in range(4)];ys.append(arr0)
   ix=np.flatnonzero(q['nom']>=0);lst.append({n:q[n][ix] for n in ['x','o','p0','nu','nom','roots','g','condition/candidate']})
  qq={n:np.concatenate([s[n] for s in lst]) for n in lst[0]};qq['actual']=np.array(ys);cases[k]=qq;by[k]=np.argsort(hashcode(qq['roots'],396631))[:min(96,len(ys))]
 return d0,cases,by
def study(arg):
 r,i,C,waves=arg;d0,cases,subs=data(r,i,C,waves);end=js(r/'practice_end.json');cycle=C['cycle'];Kgen=lambda j:(j//cycle)*cycle;last=Kgen(waves-1);allg=sorted(set([0,last]+[min(last,Kgen(int(v[0]))) for v in end['marks'].values()]));snap={t:dict(j=0,gen=0) for t in ('initial',)}
 for nm,v in end['marks'].items():snap['m'+str(int(nm)//60)]=dict(j=v[0],gen=Kgen(v[0]-1))
 snap['end']=dict(j=waves,gen=last);rg=defaultdict(lambda:defaultdict(Counter));ex={};prior={k:getprior(i,k) for k in K};bank={};seen={}
 def inc(t,key,**v):rg[t][key].update(v)
 def models(g):
  if g not in bank:bank[g]=torch.load(d0/f'condition_{g:04}.pt',map_location='cpu',weights_only=False)
  return bank[g]
 def current_for(g,role,k):
  m=restore_condition(models(g)[k+'/'+role]);z=cases[k];q=m.parts(z['x'],z['o'],z['p0'],z['nu'],z['nom']);return m,q
 def afterj(j,role,k):
  if j==0:return np.ones((4,M))/M
  d=d0/f'{j-1:03}_practice';q=arr(d/(k+'_issued.npz'));ww=q[role+'_w'].copy();p=d/'factual_answers.json'
  if p.is_file():
   for t in js(p)[k+'/'+role]:ww[t['a']]=t['after']
  return ww
 hist={};rawfin=torch.load(d0/'trained_units.pt',map_location='cpu',weights_only=False)
 for label,pt in snap.items():
  for k in K:
   z=cases[k];ll=np.arange(len(z['nom']));yy=z['actual']
   for role in RO:
    m,q=current_for(pt['gen'],role,k);w=afterj(pt['j'],role,k);var=np.einsum('nam,am->na',q['v'],w);action=choice(var,z['nom']);y=yy[ll,action];y0=yy[ll,z['nom']];sides=q['side'];key=k+'/'+role
    if label=='initial':hist[key]=(action.copy(),sides.copy(),y.copy())
    ainit,sinitial,yinit=hist[key];dlt=y-yinit;dif=int(sum(min(int(np.sum(sides[:,a]!=sinitial[:,a])),int(np.sum(sides[:,a]==sinitial[:,a]))) for a in range(4)))
    inc('time',key+'/'+label,n=len(yy),rel_natural=int((y-y0).sum()),rel_before_practice=int(dlt.sum()),actions_changed=int((action!=ainit).sum()),help=int((dlt>0).sum()),harm=int((dlt<0).sum()),partition_changes_after_best_global_relabel=dif,partition_memberships=sides.size)
    if label=='end':
     assert np.allclose(w,rawfin['final'][key]['w']) and (role!='condition' or np.array_equal(action,z['condition/candidate']))
     vv=q['v'];pool=vv.copy();pool[:,:,2]=pool[:,:,1];pool[:,:,3]=pool[:,:,1];rev=vv.copy();rev[:,:,2]=vv[:,:,3];rev[:,:,3]=vv[:,:,2]
     for nm,p in [('no_partition',pool),('invert_partition',rev)]:
      alt=choice(np.einsum('nam,am->na',p,w),z['nom']);delta=y-yy[ll,alt];inc('remove_condition',key+'/'+nm,n=len(yy),actions_changed=int((action!=alt).sum()),help=int((delta>0).sum()),harm=int((delta<0).sum()),net=int(delta.sum()))
 for gen in allg:
  qq={};mjs={}
  for k in K:
   for role in RO:mjs[k,role],qq[k,role]=current_for(gen,role,k)
  for j in range(gen,min(waves,gen+cycle-1)):
   d=d0/f'{j:03}_practice';block=js(d/'paired_questions_before_tests.json');real=js(d/'factual_answers.json');S=js(d/'ordinary.json')
   for k in K:
    z=cases[k];ix=subs[k];nom=z['nom'];Y=z['actual'];n=len(nom);ll=np.arange(n);p=arr(d/(k+'_issued.npz'));nom0=p['nom'];Q={};fund=block['tickets'][k];fail={role:np.array([not bool(t['experienced'][role]['bit']&int(p['g'][h])) for h,t in enumerate(S[k])]) for role in RO};lot=C['lottery']+17711*i+j*211+int(k=='T')*19;pr=prior[k];ctx=np.c_[(p['x']-pr.mu)/pr.sd,(p['o']-pr.ou)/pr.os]
    for role in RO:
     q=qq[k,role];w=p[role+'_w'].copy();init=calc_gain(q,Y,nom,w);prev=init;sumd=0
     # A fixed generation's network and condition stay exactly the same between these consecutive physical purchases.
     for t,s in zip(fund[role],real[k+'/'+role]):
      a=t['a'];before=w.copy();assert np.allclose(before[a],s['before']);w[a]=s['after'];post=calc_gain(q,Y,nom,w);chg=post-prev;total=int(chg.sum());sumd+=total
      vo=info(np.array(t['facts']),before,q['v'][ix],nom[ix],a);ab=choice(np.einsum('nam,am->na',q['v'],before),nom);at=choice(np.einsum('nam,am->na',q['v'],w),nom);assert vo>=-1e-6
      inc('one_pair',k+'/'+role,tickets=1,effect_changes=int((chg!=0).sum()),choice_changes=int((ab!=at).sum()),new_task_net=total,bought_help=int(total>0),bought_harm=int(total<0),bought_equal=int(total==0),predicted_value_sum=vo,per_task_true_delta_on_96=float(chg[ix].mean()));prev=post
      if role=='condition' and total and k+('/help' if total>0 else '/harm') not in ex:
       key=k+('/help' if total>0 else '/harm');h=int(np.flatnonzero(chg!=0)[0]);ex[key]=dict(source=i,wave=j,test_roots=t['roots'],same_action=a,conditions=t['side'],observed=s['observed'],belief_before=s['before'],belief_after=s['after'],new_root=int(z['roots'][h]),new_before=int(ab[h]),new_after=int(at[h]),new_actual=Y[h].tolist(),net_across_this_source=total)
     assert sumd==int((prev-init).sum());inc('one_pair',k+'/'+role,waves=1,telescoped_net=int((prev-init).sum()))
     Q[role]=mjs[k,role].parts(p['x'],p['o'],p['p0'],p['nu'],p['nom']);Q[role]['w']=p[role+'_w']
    def bills(qs):
     return {(tuple(sorted(t['roots'])),t['a']) for t in qs}
    a0,wit=select(p['g'],nom0,p['roots'],Q,fail,ctx,p['oldgap'],lot,C['pairs']);true=bills(fund['condition']);assert a0['condition']==fund['condition'] or (bills(a0['condition'])==true and all(np.isclose(x['information'],y['information'],atol=1e-11) for x,y in zip(a0['condition'],fund['condition'])));assert list(wit)==block['witness'][k]
    for nm,weights in [('misbound',p['condition_wrong']),('no_receipts',np.ones((4,M))/M)]:
     Q['condition']['w']=weights;b,_=select(p['g'],nom0,p['roots'],Q,fail,ctx,p['oldgap'],lot,C['pairs']);b0=bills(b['condition']);inc('next_questions',k+'/'+nm,waves=1,n=len(true),different=len(true-b0),changed_wave=int(b0!=true))
 return dict(source=i,metrics=dict(rg),generations=allg,examples=ex)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=HERE/('wire1' if w else 'run1');assert js(r/'exit.json')['complete'];C=js(r/'start.json')['cfg'];waves=js(r/'practice_end.json')['waves'];dst=r/'learning_v2';dst.mkdir();rg=defaultdict(lambda:defaultdict(Counter));ex={}
 with ProcessPoolExecutor(max_workers=min(4,len(C['sources']))) as pool:
  for z in pool.map(study,[(r,i,C,waves) for i in C['sources']]):
   put(dst/(str(z['source'])+'.json'),z)
   for g,t in z['metrics'].items():
    for k,v in t.items():rg[g][k].update(v)
   for k,v in z['examples'].items():ex.setdefault(k,v)
 put(dst/'all.json',dict(metrics=dict(rg),examples=ex))
if __name__=='__main__':main()
