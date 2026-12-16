from policy397 import *
from second_read397v2 import ROOT,K,js,phys,put,Counter,plan
from collections import Counter
def main():
 r=ROOT/'second2';ct=Counter();ev=[]
 for i in range(8):
  p={k:FeedbackPolicy(r/str(i),k) for k in K}
  for j in [0,1]:
   d=r/str(i)/f'{j:03}_blind';mh,*_=phys(d);up=np.load(d/'public_before.npz');whole=js(d/'whole_programs.json')
   for k in K:
    pol=p[k];q=np.load(d/(k+'_before.npz'));x=up[k+'_x'];b=q['b'];g=q['g'];leg=up[k+'_legal'];early=js(d/(k+'_early_issued.json'));live=js(d/(k+'_after_receipt_before_terminal.json'));refs=whole[k]['actual']
    for mode in ['respond','precommit','achieved','empirical','unverified_max']:
     e0,pre=pol.request(x,b,g,leg,mode);ct['early_mismatch']+=int(np.sum(e0!=early[mode]));assert np.array_equal(e0,early[mode]);obs=[tuple(mh[k,h,e][z] for z in ('o4','o5','did')) for h,e in enumerate(e0)];asked,post=pol.respond(x,b,e0,g,obs);nc=pre if mode=='precommit' else post;old=live['commands'][mode];ix=np.flatnonzero(nc!=old)
     for h in ix:
      e=int(e0[h]);src=mh[k,h,e];nat=src['nat'];oldc=int(old[h]);nw=int(nc[h]);oc=nat if oldc==5 else oldc;rc=nat if nw==5 else nw;table=q['pre'][h,e] if mode=='precommit' else live['tables'][plan(h,e)]['post'];delta=float(table[oldc]-table[nw]);err=refs[h]['branches'][plan(e,oldc)]['bit']!=refs[h]['branches'][plan(e,nw)]['bit'];ct['code_mismatch']+=1;ct['after_terminal']+=int(nat<0);ct['different_literal_live']+=int(nat>=0 and oc!=rc);ct['different_factual_terminal']+=int(err)
      if len(ev)<20:ev.append(dict(i=i,k=k,h=int(h),root=int(q['root'][h]),mode=mode,nat=nat,was=oldc,got=nw,prior_scorediff=delta,old_table=list(map(float,table)),changed_fact=err))
    q.close()
   up.close()
 put(r/'reloaded'/'difference_diagnosis.json',dict(counts=ct,first=ev))
if __name__=='__main__':main()
