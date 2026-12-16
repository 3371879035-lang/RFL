"""Same measured states across learner ages; literal 2:3 transport; equal-price inquiry comparison with the very same frozen model."""
from practice392 import *
from read392 import gz,add as count
from scope_rule391 import walk,rules
from program391 import livefeatures
from concurrent.futures import ProcessPoolExecutor
import argparse

def checkpoint(parent,stamps):
 return {s:policy_load(parent/(s+'.pt')) for s in stamps}
def collector(r,i,c,stamps,wire):
 torch.set_num_threads(1);parent=r/str(i);packs=checkpoint(parent,stamps);pol={};ages={};D=defaultdict(Counter);F=defaultdict(Counter);Q=defaultdict(Counter);examples={};balance=Counter()
 for s,dd in packs.items():
  for nm,v in dd.items():
   ages[s+'/'+nm]=dict(steps=v['steps'],seen=v['learned_examples'],kept_gen=v['kept_gen'])
   for tag in ('current','kept'):pol[s,nm,tag]=Actor.unpack(v[tag])
 if i==3:
  raw=models(3,'T')[0];target=rules(raw)[8];assert target['observable']=='public_nom4_3';rule=target
 else:rule=None
 for j in range(c['blind_panels']):
  d=parent/f'{j:03}_blind';sco=arr(d/'before_scout.npz');f=arr(d/'before_tests.npz');ff=js(d/'fact_tickets.json');recs={tuple(k):(o,sub,exe) for k,o,sub,exe in gz(d/'public_receipts.jsonl.gz')} if i==3 else {}
  for k in K:
   t=k+'_';orig=f[t+'inc'];ok=f[t+'ok'];x=f[t+'x'];n=len(x);idx=np.flatnonzero(ok);oo=ff[k+'/ask']['paid'];assert np.array_equal(idx,np.array([u['h'] for u in oo],int));rows=dict(zip(idx,oo));inc=np.maximum(0,orig)
   Y=yscore(np.array([u['B'] for u in oo],int)[:,None],np.array([u['bn'] for u in oo],int).reshape(-1,4),np.array([u['goal'] for u in oo],int)[:,None]);n0=np.arange(len(Y));yo=Y[n0,inc[idx]];ones={}
   for arm in ARMS:
    nm=k+'/'+arm
    for tag,initial in [('current','cur'),('kept','kept')]:
     first=None
     for s in stamps:
      model=pol[s,nm,tag];fc=model.forward(x,inc);act=fc['action'];chosen=act[idx];yv=Y[n0,chosen];delta=yv-yo
      if first is None:first=chosen.copy()
      if s=='frozen':
       assert np.array_equal(act,f[t+arm+'_'+initial+'_action'])
       if tag=='current' and arm=='ask':askfc=fc
      d0=Y[n0,chosen]-Y[n0,first];v=D[k+'/'+arm+'/'+tag+'/'+s];count(v,n=len(idx),loss=(yv<0).sum(),safe=(yv>0).sum(),net=yv.sum(),own=yo.sum(),relative=delta.sum(),helps=(delta>0).sum(),hurts=(delta<0).sum(),changed=(chosen!=inc[idx]).sum(),vs_initial=d0.sum(),gain_initial=(d0>0).sum(),lose_initial=(d0<0).sum())
   if i==3 and k=='T':
    pre=sco[t+'pre'];ab=sco[t+'ab'];ky=sco[t+'ky'];slot=sco[t+'u']
    for h,v in rows.items():
     paths=[];noms=[];pairs=[]
     for p in (slot[h],1-slot[h]):
      key=tuple(ky[h])+(ab[h,p],);o,sub,exe=recs[key];noms.append(o[-1][9] if len(o)==5 else -1)
      p0=walk(raw,np.r_[pre[h,p],livefeatures(o[3],o[4],sub[3],exe[3])]) if len(o)==5 else {};paths.append(p0)
     if paths[0].get(8)!=1:continue
     assert noms[0]==3
     group='same_right' if paths[1].get(8)==1 else 'other_left' if 8 in paths[1] else 'elsewhere' if v['paired'] else 'ended'
     def effect(bs):
      y=yscore(v['B'],np.array(bs),v['goal']);return int(y[2]-y[3])
     dn=effect(v['bn']);df=effect(v['bf']) if v['paired'] else None
     for flag in (['all','incoming3'] if orig[h]==3 else ['all']):
      for region in ('combined',group):
       z=F[region+'/'+flag];count(z,n=1,nat_better=dn>0,nat_worse=dn<0,nat_tie=dn==0,nat_net=dn)
       if df is not None:count(z,paired=1,donor_better=df>0,donor_worse=df<0,donor_tie=df==0,donor_net=df,strict=dn*df<0,different=dn!=df)
     label=group+'/'+('strict' if df is not None and df*dn<0 else 'natural_help' if dn>0 else 'natural_hurt' if dn<0 else 'same')
     if label not in examples:examples[label]=dict(source=i,panel=j,root=v['root'],natural_first=int(slot[h]),first_requests=ab[h].tolist(),incoming=int(orig[h]),goal=v['goal'],base=v['B'],natural_end=v['bn'],other_end=v['bf'],natural2vs3=dn,other2vs3=df,default=noms)
   model=pol['frozen',k+'/ask','current'];order=np.random.default_rng(392871533+i*477+int(k=='T')*78637+j*193).permutation(n)
   for l in range(0,n,c['pool']):
    pool=order[l:l+c['pool']];hs=pool[ok[pool]];seed=392887769+i*1289+int(k=='T')*79+j*3711+l;fc=slicing(askfc,hs)
    for arm in ('ask','paired'):
     nm=k+'/'+arm;z=Q[nm];credit=balance[nm]+c['credit']-4*len(pool);count(z,pools=1,prefix=4*len(pool),allowance=c['credit'],total_candidates=len(pool))
     plans=top_questions(model,x[hs],inc[hs],fc,seed,arm)
     for plan in plans:
      if credit<232:break
      a,b=plan['actions'];two=[rows[hs[h]] for h in plan['h']];price=sum(q['terminal_steps']+q['other_prefix'] for q in two);assert price<=232;credit-=price;count(z,term_and_other=price,purchased_roots=2,cards=1);vv=[]
      for v in two:
       if not v['paired']:continue
       yn=yscore(v['B'],np.asarray(v['bn']),v['goal']);yf=yscore(v['B'],np.asarray(v['bf']),v['goal']);dn=yn[:,None]-yn;df=yf[:,None]-yf
       count(z,complete_roots=1,anystrict=(dn*df<0).any(),anystep=(dn!=df).any(),asked_strict=dn[a,b]*df[a,b]<0,asked_changes=dn[a,b]!=df[a,b]);vv.append(int(dn[a,b]-df[a,b]))
      if len(vv)==2 and plan['node']>=0:
       lv,rv=plan['interaction'];exd=vv[0]-vv[1];pr=lv-rv;count(z,hypotheses=1,direction_correct=pr*exd>0,wrong=exd!=0 and pr*exd<=0,tie=exd==0,predicted_flip=lv*rv<0,observed_flip=vv[0]*vv[1]<0,aligned_flip=lv*rv<0 and vv[0]*vv[1]<0 and lv*vv[0]>0)
     balance[nm]=credit
 for nm,v in balance.items():
  Q[nm]['closing']=v;assert Q[nm]['allowance']==Q[nm]['prefix']+Q[nm]['term_and_other']+v
 return dict(i=i,trajectory=D,focal=F,query=Q,ages=ages,old_rule=rule,examples=examples)
def worker(arg):return collector(*arg)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=E/('wire1' if w else 'run1');en=js(r/'exit.json');assert en['complete'];c=js(r/'start.json')['cfg'];st=['initial']+([] if w else ['time_600','time_1200'])+['frozen'];out=r/'held_trajectory';out.mkdir();S={x:defaultdict(Counter) for x in ('trajectory','focal','query')};examples={};rule=None
 with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as pp:
  for v in pp.map(worker,[(r,i,c,st,w) for i in c['sources']]):
   put(out/f"{v['i']}.json",v);examples.update(v['examples']);rule=rule or v['old_rule']
   for n in S:
    for nm,z in v[n].items():S[n][nm].update(z)
 put(out/'summary.json',dict(**S,rule=rule,examples=examples,training=js(r/'train_end.json')))
if __name__=='__main__':main()
