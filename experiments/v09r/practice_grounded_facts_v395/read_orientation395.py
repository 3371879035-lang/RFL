from orientation395 import *
def one(arg):
 r,i,C=arg;d0=r/str(i);L=js(LAST/'app1'/str(i)/'library.json');P={k:init394(i,k)['augmented'] for k in K};accept=js(d0/'accepted_before_new_tasks.json');qa=defaultdict(Counter);panels=defaultdict(Counter);ex={};co=Counter();EYE=np.eye(4)
 for ph,j in [('trial',0)]+[('blind',k) for k in range(C['blind_panels'])]:
  d=d0/f'{j:03}_{ph}';plans=js(d/'frozen_all_before_action.json');rs=js(d/'real_whole_outcomes.json');Z=arr(d/'public_before.npz');stored=stored_paths(d);cost=js(d/'native_cost.json');assert len(stored)==cost['episodes'];co.update(cost);used=set()
  for k,z0 in rs.items():
   z=pubz(Z,k);V=View(z,L[k],P[k]);B=arr(d/(k+'_prediction.npz'));cmd=plans[k]['commands'];assert plans[k]['pairs']==[list(t) for t in V.meta];truth=[];fs=[];sumy=Counter()
   for h,rr in enumerate(z0):
    w=rr['ref'];used.add(w['id']);b0,fb,root,hh,k0=stored[w['id']];assert b0==w['bit'] and (root,hh,k0)==(rr['root'],h,k)==(int(z['ids'][h]),h,k);op={};f={};y={}
    for a in V.options[h]:
     q=rr['plans'][str(a)];sid=q['id'];used.add(sid);bit,f[a],rt,hh,kc=stored[sid];assert (rt,hh,kc)==(root,h,k) and bit==q['bit'];op[a]=bit;y[a]=uof(b0,bit,z['g'][h])
    ys={n:y[acts[h]] for n,acts in cmd.items()};assert ys==rr['realized'];sumy.update(ys)
    for ii in V.of[h]:
     a,b=V.pairs[ii];truth.append(b0*16+op[a]*4+op[b]);fs.append(f[a]-f[b])
    if ph=='blind':
     for n,v in ys.items():
      diff=v-ys['prior'];q=qa[k+'/'+n];q.update(n=1,changed=int(cmd[n][h]!=cmd['prior'][h]),help=int(diff>0),harm=int(diff<0),net=diff);panels[k+'/'+n+'/'+str(j)].update(net=diff)
     for a,b in [('factored_conditional','flat_joint'),('factored_joint','flat_joint'),('flat_conditional','flat_joint'),('factored_conditional','factored_joint')]:
      diff=ys[a]-ys[b];q=qa[k+'/'+a+':'+b];q.update(n=1,changed=int(cmd[a][h]!=cmd[b][h]),help=int(diff>0),harm=int(diff<0),net=diff)
      if diff and a=='factored_conditional' and b=='flat_joint':
       key=k+('/help' if diff>0 else '/harm')
       if key not in ex:ex[key]=dict(source=i,panel=j,root=root,goal=int(z['g'][h]),reference=b0,terminal_bits=op,issued={n:acts[h] for n,acts in cmd.items()},y=ys)
   T=np.asarray(truth);Y=UT[V.g,T];Fv=np.array(fs);AE=np.where(np.isfinite(Fv),np.sign(np.nan_to_num(Fv))+1,3).astype(int);C0=CELL[T];dif=ADD[C0];orientation=DIR[T];n=len(T);ii=np.arange(n);rows=Y!=0
   for nm in VARS:
    pt=B[nm+'_joint'];pc=B[nm+'_unordered'];po=B[nm+'_orientation'];pf=B[nm+'_facts'];assert np.allclose(pt.sum(1),1,atol=2e-6);ds=(pt*UT[V.g]).sum(1);assert np.array_equal(V.command(ds)[0],cmd[nm]);assert np.allclose(pc[:,difcells],pt[:,U0[difcells]]+pt[:,U1[difcells]],atol=2e-6);sj=po[ii,DIX[C0]];orient_prob=np.where(orientation,sj,1-sj);assert np.allclose(pc[ii,C0]*np.where(dif,orient_prob,1),pt[ii,T],atol=2e-6)
    if ph=='trial':assert accept[k+'/'+nm]==(sumy[nm]>sumy['prior']);continue
    assert cmd[nm+'/selected']==(cmd[nm] if accept[k+'/'+nm] else cmd['prior']);right=(sj>=.5)==(orientation==1);q=qa[k+'/'+nm];q.update(cells=n,facts_differ=int(dif.sum()),direction_correct=int((dif&right).sum()),equal_score_still_direction=int((dif&~rows).sum()),direction_correct_on_equal_score=int((dif&~rows&right).sum()),separable_by_utility=int(rows.sum()),rank_correct=int((rows&(np.sign(ds)==np.sign(Y))).sum()),joint_nll=float(-np.log(np.maximum(pt[ii,T],1e-30)).sum()),unordered_nll=float(-np.log(np.maximum(pc[ii,C0],1e-30)).sum()),conditional_nll=float(-np.log(np.maximum(orient_prob[dif],1e-30)).sum()),process_entries=AE.size,process_brier_sum=float(((pf-EYE[AE])**2).sum()))
  assert used==set(stored)
 assert co['episodes']==js(d0/'done.json')['cost']['episodes'] and co['steps']==js(d0/'done.json')['cost']['steps'];return dict(source=i,metrics=qa,panels=panels,cost=co,examples=ex,accepted=accept,fit=js(d0/'fit.json'))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=ROOT/('orient_wire1' if w else 'orient1');assert js(r/'exit.json')['complete'];c=js(r/'start.json')['cfg'];d=r/'readout';d.mkdir();o=defaultdict(Counter);p=defaultdict(Counter);co=Counter();ex={}
 with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as pp:
  for v in pp.map(one,[(r,i,c) for i in c['sources']]):
   put(d/(str(v['source'])+'.json'),v)
   for n,q in v['metrics'].items():o[n].update(q)
   for n,q in v['panels'].items():p[n].update(q)
   for n,x in v['examples'].items():ex.setdefault(n,x)
   co.update(v['cost'])
 put(d/'all.json',dict(metrics=o,panels=p,cost=co,examples=ex))
if __name__=='__main__':main()

