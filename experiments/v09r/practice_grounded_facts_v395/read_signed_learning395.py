"""Reuse genuinely completed unseen four-action menus to compare before/after personally paid practice, with the FIXED physical comparator for every checkpoint."""
from signed_head395 import Response
from receipt_net395 import mlp
from receipt_data395 import *
from concurrent.futures import ProcessPoolExecutor
import argparse
def restore(q,H):
 m=object.__new__(Response);m.ou=q['shift'];m.os=q['scale'];m.mu=q['mu'];m.sd=q['sd'];m.centres=q['centres'];m.K=len(m.centres);m.H=H;m.temp=q['temp'];m.dist=q['freq']
 m.pnet=mlp(len(m.mu),m.K);m.pnet.load_state_dict(q['pnet']);m.pnet.eval();m.mods={}
 for lab,w in q['net'].items():
  net=mlp(len(m.mu)+m.K+4,len(w['4.bias']));net.load_state_dict(w);m.mods[lab]=net.eval()
 return m
def one(arg):
 r,i,C=arg;base=r/str(i);snap=sorted(int(p.stem.split('_')[1]) for p in base.glob('learned_*.pt'));S={g:torch.load(base/f'learned_{g}.pt',map_location='cpu',weights_only=False) for g in snap};m=defaultdict(Counter);ex={};H=arr(ROOT/'timing_history'/(str(i)+'U.npz'))['A'].shape[1];nets={(g,k):restore(S[g][k],H) for g in snap for k in K};nt=defaultdict(Counter)
 for k in K:
  for d in sorted(base.glob('*_practice')):
   p=d/(k+'_personal.npz')
   if not p.is_file():continue
   t=arr(p);correct=lambda b,a,g:uof(b,a,g)
   for T,goal in zip(t['T'],t['g']):
    b=T//16;n=T//4%4;a=T%4;diff=uof(b,a,goal)-uof(b,n,goal);nt[k].update(trials=1,confirmed_better=int(diff>0),confirmed_worse=int(diff<0),same_utility_different_facts=int(not diff and a!=n),same_terminal=int(a==n))
 for j in range(C['blind_panels']):
  d=base/f'{j:03}_blind';R=js(d/'received_then_committed.json');A=js(d/'whole_policy_realizations.json');service=js(d/'ordinary_service.json');Z=arr(d/'public_before.npz')
  for k in K:
   P=arr(d/(k+'_plan_before_first_action.npz'));z=pubz(Z,k);ids=z['ids'];rec=R[k];cc=rec['final_commands_before_outcome'];B={};fore={};sources={}
   live=np.array([t['obs5'] is not None for t in rec['prefix']]);hf=np.flatnonzero(live);X=np.stack([data4(x,a) for x,a in zip(z['x'],P['u'])]);obs=np.zeros((len(ids),15),np.float32);nom=np.array([t['natural'] for t in rec['prefix']])
   for h in hf:
    p=rec['prefix'][h];obs[h]=observed(z['o4'][h],p['obs5'],p['executed4'])
   for g in snap:
    model=nets[g,k];tab=model.tables(X,z['g']);plans=model.precommit(tab,P['uniforms']);code=model.encode(obs);ll=np.arange(len(ids));live_gain=tab['u']['process'][ll,code];raw=plans['live'][ll,code];choice=np.where(live,np.where(raw<0,nom,raw),-3);B[g]=choice;fore[g]=live_gain;sources[g]=code
   assert np.array_equal(B[max(snap)],cc['live']) and np.allclose(fore[max(snap)][hf],P[str(max(snap))+'_process_value'][hf,np.array(rec['actual_code'][str(max(snap))])[hf]],atol=5e-6)
   for h,re in enumerate(A[k]):
    if not live[h]:continue
    root=int(ids[h]);goal=z['g'][h];b=service[k][h]['prior']['bit'];facts={int(n):v['bit'] for n,v in re['branches'].items()};f={n:uof(b,a,goal) for n,a in facts.items()};real=np.array([f[n]-f[nom[h]] for n in range(4)]);key=k+'/before_after';p=B[0][h];q=B[max(snap)][h];diff=f[q]-f[p];n=m[key];n.update(n=1,changed=int(q!=p),help=int(diff>0),harm=int(diff<0),net=diff,nonzero_labels=int((real!=0).sum()))
    for g in snap:
     v=fore[g][h];n=m[k+'/fit'+str(g)];n.update(n=1,vs_natural=f[B[g][h]]-f[nom[h]],vs_original=f[B[g][h]]-f[cc['original'][h]],nonzero_labels=int((real!=0).sum()),correct_sign=int(((real!=0)&(np.sign(v)==np.sign(real))).sum()),squared_error=float(((v-real)**2).sum()),option_count=len(real))
    tag=k+('/help' if diff>0 else '/harm')
    if diff and tag not in ex:ex[tag]=dict(source=i,panel=j,root=root,goal=int(goal),ref=b,natural=int(nom[h]),actual_facts=facts,values=real.tolist(),before_request=int(p),after_request=int(q),before_predict=fore[0][h].tolist(),after_predict=fore[max(snap)][h].tolist(),own_cue=rec['prefix'][h])
 return dict(source=i,metrics=m,collected=nt,examples=ex)
def main():
 p=argparse.ArgumentParser();p.add_argument('--wire',action='store_true');a=p.parse_args();r=ROOT/('signed_wire1' if a.wire else 'signed1');C=js(r/'start.json')['cfg'];assert js(r/'exit.json')['complete'];d=r/'learning_readout';d.mkdir();o=defaultdict(Counter);ct=defaultdict(Counter);ex={}
 with ProcessPoolExecutor(max_workers=min(3,len(C['sources']))) as pool:
  for z in pool.map(one,[(r,i,C) for i in C['sources']]):
   put(d/(str(z['source'])+'.json'),z)
   for k,v in z['metrics'].items():o[k].update(v)
   for k,v in z['collected'].items():ct[k].update(v)
   for k,v in z['examples'].items():ex.setdefault(k,v)
 put(d/'all.json',dict(metrics=o,collected=ct,examples=ex))
if __name__=='__main__':main()
