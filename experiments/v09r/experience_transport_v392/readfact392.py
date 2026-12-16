"""Read freshly tried first/second policies from native public events, never from an oracle-supplied next action."""
from common392 import *
from concurrent.futures import ProcessPoolExecutor
import argparse,itertools
def gr(p):
 with gzip.open(p,'rt',encoding='utf8') as f:return list(map(json.loads,f))
def add(s,**v):s.update({k:int(x) for k,x in v.items()})
def go(args):
 r,i,w=args;d=r/str(i);co=Counter();P=defaultdict(Counter);C=defaultdict(Counter);F=defaultdict(Counter);M=defaultdict(Counter);O=defaultdict(Counter);X={};choice=js(d/'whole_trial_choices.json');ar=arr(d/'disjoint_training_roles.npz');train=js(d/'training.json')
 for k in K:
  ids=ar[k+'_ids'];fold=ar[k+'_fold'];assert len(np.unique(ids))==len(ids) and np.array_equal(fold,hashcode(ids,3928553)%10) and sum(fold<6)==train[k]['fit']
 for ph,n0 in [('trial',1),('blind',1 if w else 2)]:
  for j in range(n0):
   p=d/f'{j:03}_{ph}';N={tuple(key):(b,tr,rc) for key,b,tr,rc in gr(p/'routes.jsonl.gz')};R={tuple(key):(ob,ss,ee) for key,ob,ss,ee in gr(p/'receipts.jsonl.gz')};W={(h['k'],h['h']):h for h in gr(p/'uninterrupted.jsonl.gz')};used=set();co.update(terminal_routes=len(N),terminal_steps=sum(len(t) for b,t,rc in N.values()),scouted_steps=sum(len(ss) for ob,ss,ee in R.values()),stream_sessions=len(W),stream_steps=sum(v['steps'] for v in W.values()))
   for key,(bz,tr,rc) in N.items():
    ob,ss,ee=R[key[:-1]];assert ob[:4]==[v[0]+[v[1]] for v in tr[:4]] and ss==[v[1] for v in rc[:4]] and ee==[v[2] for v in rc[:4]]
    if len(ob)==5:assert tr[4][0]+[tr[4][1]]==ob[4] and rc[4][1]==(ob[4][9] if key[-1]<0 else key[-1])
   for k in K:
    f=arr(p/(k+'_before_earlier_action.npz'));g=f['g'];slot=f['u'];early=f['early'];n=len(g);idx=np.arange(n);o=arr(p/(k+'_before_terminal.npz'));z=arr(p/(k+'_actual.npz'));bits=z['bits'];actual=z['exe'];b=z['B'];yy=yscore(b[:,None,None],bits,g[:,None,None]);nm=o['nom'];ok=o['reach'];inc=o['inc'];assert np.array_equal(b,bits[idx,0,np.maximum(nm[:,0],0)])
    for h in range(n):
     for t in (0,1):
      kk=tuple(f['ky'][h])+(f['ab'][h,t],);ob,ss,ee=R[kk];assert ok[h,t]==(len(ob)==5)
      for aa in range(4):
       key=kk+(-1 if not ok[h,t] or aa==nm[h,t] else aa,);used.add(key);bz,tr,rc=N[key];assert bz==bits[h,t,aa] and actual[h,t,aa]==(rc[4][2] if ok[h,t] else -1)
    for h in f['audit']:
     vv=W[k,h];a,cmd=o['early'][h];assert vv['root']==f['ids'][h] and vv['first']==a and vv['end']==bits[h,a,cmd] and (not ok[h,a] or cmd==vv['request4'])
    opts=('base','own','request','execution','both','late','other','early')+(() if ph=='trial' else ('selected','project'));yout={};own=yy[idx,slot,np.maximum(inc[idx,slot],0)]
    for name in opts:
     u,cmd=o[name].T;y=yy[idx,u,cmd];assert np.array_equal(z[name],y);yout[name]=y
     assert name!='early' or np.array_equal(u,f['chosen_first'])
     for role,ii in [('',idx),('/main',idx[f['role']==0]),('/raw',idx[f['role']==1])]:
      dx=y[ii]-own[ii];add(P[ph+'/'+k+'/'+name+role],n=len(ii),safe=(y[ii]>0).sum(),lost=(y[ii]<0).sum(),net=y[ii].sum(),relative=dx.sum(),help=(dx>0).sum(),hurt=(dx<0).sum(),alternate=(u[ii]!=slot[ii]).sum())
    if ph=='trial':
     win='own'
     for m in ('late','early'):
      if yout[m].sum()>yout[win].sum():win=m
     assert choice[k]['local']==win and choice[k]['project']==(win if yout[win].sum()>0 else 'base')
    if ph!='blind':continue
    assert np.array_equal(o['selected'],o[choice[k]['local']]) and np.array_equal(o['project'],o[choice[k]['project']])
    for a,b0 in [('both','execution'),('both','request'),('execution','request'),('late','own'),('early','late'),('early','other'),('selected','own'),('early','own')]:
     delta=yout[a]-yout[b0];changed=(o[a]!=o[b0]).any(1);add(C[k+'/'+a+'>'+b0],n=n,changed=changed.sum(),better=(delta>0).sum(),worse=(delta<0).sum(),net=delta.sum());assert not np.any((~changed)&(delta!=0))
     for sign in (1,-1):
      ix0=np.flatnonzero(delta*sign>0);tag=k+'/'+a+'>'+b0+('/better' if sign>0 else '/worse')
      if len(ix0) and tag not in X:
       h=int(ix0[0]);X[tag]=dict(i=i,panel=j,root=int(f['ids'][h]),g=int(g[h]),natural=int(slot[h]),natural_request=int(f['ab'][h,slot[h]]),first_requests=f['ab'][h].tolist(),earlier_choice=int(early[h]),first_rule_leaf=int(f['leaf'][h]),policies={m:o[m][h].tolist() for m in opts},ends=bits[h].tolist(),exe=actual[h].tolist(),baseline=int(z['B'][h]))
    both=ok.all(1);mx=yy.max(2);reachable=(mx[idx,slot]<=own)&(mx[idx,1-slot]>own)&both;unavoidable=(mx[idx,slot]<0)&(mx[idx,1-slot]>=0)&both;gains=(mx[idx,slot]<1)&(mx[idx,1-slot]==1)&both;diff=(f['chosen_first']!=slot);YA=yout['early']
    add(O[k],n=n,only_earlier_can_improve=reachable.sum(),switched_at_those=(reachable&diff).sum(),helped_at_those=(reachable&(YA>own)).sum(),unavoidable_loss_if_stay=unavoidable.sum(),avoided_earlier=(unavoidable&(YA>=0)).sum(),safe_gain_only_other=gains.sum(),actually_safe=(gains&(YA==1)).sum(),opposite_only_strictly_worse=((mx[idx,1-slot]<own)&both).sum(),unnecessary_switch_harmed=(diff&(YA<own)).sum())
    joint=o['joint'].reshape(n,2,3,4,4,4);pex=o['exe'].reshape(n,2,4,4);qe=o['qe'].reshape(n,2,4,4,4);qae=o['qae'].reshape(n,2,4,4,4,4);scores=o['v'].reshape(n,2,3,4);ii=idx[ok[idx,slot]];p0=slot[ii];g0=g[ii];bobs=z['B'][ii];Eo=actual[ii,p0];Zo=bits[ii,p0];uu=yy[ii,p0]
    for a in range(4):
     e0=Eo[:,a];y0=Zo[:,a];m=M[k];prob=pex[ii,p0,a];add(m,receipt_predictions=len(ii),top1=(prob.argmax(1)==e0).sum());m['receipt_nll']+=float(-np.log(np.maximum(prob[np.arange(len(ii)),e0],1e-30)).sum())
     for mi,mode in enumerate(('request','execution','both')):
      pp=joint[ii,p0,mi,a].reshape(-1,16);target=bobs*4+y0;mm=F[k+'/'+mode];mm['n']+=len(target);mm['joint_nll']+=float(-np.log(np.maximum(pp[np.arange(len(ii)),target],1e-30)).sum());mm['joint_brier']+=float(np.square(pp-np.eye(16)[target]).sum())
    for a,b0 in itertools.combinations(range(4),2):
     same=Eo[:,a]==Eo[:,b0];dz=Zo[:,a]!=Zo[:,b0];dy=uu[:,a]-uu[:,b0];sidx=np.flatnonzero(same)
     add(M[k],pairs=len(ii),same_receipt=same.sum(),same_different_end=(same&dz).sum(),same_different_net=(same&(dy!=0)).sum())
     for label,si in [('all_same',sidx),('same_diff_end',np.flatnonzero(same&dz))]:
      for mi,mode in enumerate(('request','execution','both')):
       est=scores[ii,p0,mi,a]-scores[ii,p0,mi,b0];truth=dy[si];add(M[k+'/'+label+'/'+mode],n=len(si),informative=(truth!=0).sum(),correct=((truth!=0)&(np.sign(est[si])==np.sign(truth))).sum())
      for mode,fun in [('execution',lambda aj,sub:qe[ii[sub],p0[sub],bobs[sub],Eo[sub,aj]]),('both',lambda aj,sub:qae[ii[sub],p0[sub],bobs[sub],aj,Eo[sub,aj]])]:
       m=M[k+'/'+label+'/after_'+mode];v=yscore(bobs[si,None],np.arange(4)[None,:],g0[si,None]);sout=[]
       for aj in (a,b0):
        prob=fun(aj,si);target=Zo[si,aj];m['n']+=len(si);m['nll']+=float(-np.log(np.maximum(prob[np.arange(len(si)),target],1e-30)).sum());sout.append((prob*v).sum(1))
       truth=dy[si];add(m,informative=(truth!=0).sum(),correct=((truth!=0)&(np.sign(sout[0]-sout[1])==np.sign(truth))).sum())
   assert used==N.keys()
 return dict(i=i,counts=co,policies=P,compare=C,facts=F,mechanism=M,opportunity=O,examples=X)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=E/('fact_wire1' if w else 'fact1');assert js(r/'exit.json')['complete'];cfg=js(r/'start.json')['cfg'];o=r/'readout';o.mkdir();co=Counter();D={k:defaultdict(Counter) for k in ('policies','compare','facts','mechanism','opportunity')};ex={}
 with ProcessPoolExecutor(max_workers=min(5,len(cfg['sources']))) as pp:
  for v in pp.map(go,[(r,i,w) for i in cfg['sources']]):
   put(o/f"{v['i']}.json",v);co.update(v['counts'])
   for name,d in D.items():
    for k,q in v[name].items():d[k].update(q)
   for k,q in v['examples'].items():ex.setdefault(k,q)
 old=js(r/'summary.json')
 for k,v in old['policies'].items():
  for f in ('n','safe','lost','net'):assert D['policies'][k][f]==v[f]
 for ac,bc in [('terminal_routes','other_routes'),('terminal_steps','other_terminal_steps'),('scouted_steps','preview_steps'),('stream_sessions','uninterrupted'),('stream_steps','uninterrupted_steps')]:assert co[ac]==sum(old['cost'][p+'/'+bc] for p in ('trial','blind'))
 put(o/'summary.json',dict(counts=co,**D,examples=ex,choices=old['choices']))
if __name__=='__main__':main()
