"""Check issued forecasts and decisions against saved, completed simulator trajectories; no simulator execution."""
from ports395 import *
from belief395 import UT,events
from concurrent.futures import ProcessPoolExecutor
import argparse
def yref(t,g):return int(UT[g,t])
def src(args):
 r,i,C,waves=args;d0=r/str(i);lib=js(LAST/'app1'/str(i)/'library.json');pc={k:init394(i,k)['augmented'] for k in K};o=defaultdict(lambda:defaultdict(Counter));examples={};co=Counter();state={k+'/'+role:None for k in K for role in ('aligned','scalar','terminal','scrambled','ordinary')};opts=js(d0/'selected_before_holdout.json');seen={k:set() for k in K};birth={};keys=defaultdict(set);adopts=[];imp=defaultdict(Counter)
 def tally(group,key,**v):o[group][key].update(v)
 for ph,j in [('practice',h) for h in range(waves)]+[('trial',0)]+[('blind',j) for j in range(C['blind_panels'])]:
  d=d0/f'{j:03}_{ph}';z0=arr(d/'public_before.npz');p0=js(d/'submitted_before_service.json');st=p0['stage'];m=p0['history'];sn=p0['state'];assert sn['ret']==state;G=sn['latest'];cost=js(d/'physical_cost.json')['counts'];co.update(cost);tra={};sv4={};sv5={}
  with gzip.open(d/'physical.jsonl.gz','rt',encoding='utf8') as f:
   for l in f:
    v=json.loads(l);kind,n=v[:2]
    if kind=='send4':sv4[n]=v[2:];continue
    if kind=='send5':sv5[n]=v[2:];continue
    assert kind=='finished' and n not in tra;k,h,root,tag,slot,b,tr,sb,did=v[2:];t=k+'_';assert root==z0[t+'ids'][h] and len(tr)>=4 and len(tr)<=14 and sb[:3]==z0[t+'Q'][h].tolist() and did==[a[2] for a in tr[:len(did)]] and [x[0]+[x[1]] for x in tr[:4]]==z0[t+'O'][h].tolist()
    rq=z0[t+'ab'][h,slot];assert sb[3]==(tr[3][1] if rq<0 else rq);a4=a5=-1;o4=o5=None
    if len(tr)>4:
     kc,hc,r0,tg,sl,a4,generation=sv4.pop(n);assert (kc,hc,r0,tg,sl,a4)==(k,h,root,tag,slot,sb[4]);o4=tr[4][0]+[tr[4][1]]
     if tag!='reference':assert o4==z0[t+'o4'][h].tolist()
    if len(tr)>5:
     u,e,o5,a5=sv5.pop(n);assert [u,e,o5,a5]==[sb[4],did[4],tr[5][0]+[tr[5][1]],sb[5]]
    tra[n]=(k,h,tag,int(b),len(tr),factual(tr),slot,a4,a5,o4,o5,did)
  assert not sv4 and not sv5 and len(tra)==cost['episodes'] and sum(v[4] for v in tra.values())==cost['steps'];used=set()
  def real(v,h,op,rec):
   n=rec['id'] if isinstance(rec,dict) else rec;used.add(n);kk,hh,tag,bit,L,f,slot,a4,a5,o4,o5,did=tra[n];assert kk==k and hh==h
   if isinstance(rec,dict):assert [bit,L,a4,a5]==[rec[z] for z in ('bit','steps','req4','req5')]
   if op==-2:assert tag=='reference' and slot==0
   else:
    assert tag=='program/'+str(op) and slot==v.z['p0'][h]
    if a4>=0:
     x=v.z['x'][h];rw,rn=apply(v.program[op],x,v.z['base'][h],v.z['legal'][h]);assert a4==rw
     if a5>=0:
      from world394 import later,zx
      assert a5==later(rn,zx(x,o4,o5,a4,did[4]) if rn and rn['v']>=0 and rn['after'] else (),o5[9])
   return bit,f
  if st=='discover':
   base=js(d/'ordinary_first.json');tk=js(d/'test_committed_before_intervention.json');labels=js(d/'personal_evidence.json')
  else:ex=js(d/'experienced_whole_programs.json');cmp=js(d/'comparison_after_experience.json')
  for k in K:
   z=pubz(z0,k);V=View(z,lib[k],pc[k]);mh=m[k];g=V.g;vv=V.v;pred=arr(d/(k+'_forecasts_before.npz'));modes=mh['choices'];pcur={t:np.array(a) for t,a in modes.items()};assert [list(v) for v in V.meta]==mh['paired_index'] and len(z['ids'])==len(set(map(int,z['ids']))) and not seen[k].intersection(z['ids']);seen[k].update(z['ids'])
   for role,qs in mh['questions'].items():
    code=k+'/'+role
    for col,cut in qs:
     which=FN[col]+'@'+str(cut)
     if which not in keys[code]:keys[code].add(which);tally('hypotheses',code,**{'born_initial' if G==0 else 'born_after_new_feedback':1})
   assert np.array_equal(pcur['prior'],[max(opts,key=q.get) for opts,q in zip(V.options,V.val)])
   for role in (('aligned','ordinary') if st=='discover' else ('scalar','terminal','scrambled','aligned','ordinary')):
    cmd=V.command(pred[role+'_ds'])[0];assert np.array_equal(pcur[role+'/shadow'],cmd)
   if st=='discover':
    for h,rec in enumerate(base[k]):
     bt,_=real(V,h,-2,rec['ref']);res={}
     for a,tag in [('D','aligned/ret'),('O','ordinary/ret'),('prior','prior')]:
      cc=rec[a];op=cc['op'];assert op==pcur[tag][h];b,_=real(V,h,op,cc['path']);goal=int(z['g'][h]);assert cc['failed']==(not bool(b&goal));res[a]=uof(bt,b,goal)
     for a in ('D','O'):
      delta=res[a]-res['prior'];tally('service',k+'/'+a,n=1,net=delta,better=int(delta>0),worse=int(delta<0),miss=int(rec[a]['failed']))
    for arm,role in [('D','aligned'),('O','ordinary')]:
     key=k+'/'+arm;cards=tk[key];Q=mh['questions'][role];paid=labels[key];assert len(cards)==len(paid)==min(C['paid'],len(mh['schedule']));stored=arr(d/(k+arm+'_observed.npz')) if paid else None;costs=0
     for n,(c,y) in enumerate(zip(cards,paid)):
      h,a,b=(c[x] for x in ('h','a','b'));at=c['at'];j0=c['event_index'];assert V.meta[at]==(h,a,b) and c['root']==y['root']==int(z['ids'][h]);rec=base[k][h]
      if c['trigger']:assert arm=='D' and rec[arm]['failed'] and rec[arm]['op'] in (a,b) and rec[arm]['path']['id']==c['failure_path']
      else:assert at==mh['draw'][str(h)][0]
      bt,_=real(V,h,-2,y['ref']);ba,fa=real(V,h,a,y['paths'][0]);bb,fb=real(V,h,b,y['paths'][1]);f=fa-fb;T=bt*16+ba*4+bb;delta=yref(T,V.g[at]);ev=events(f[None,:],Q)[0,j0];assert (T,delta,int(ev))==(y['T'],y['d'],y['answered']);assert stored['root'][n]==y['root'] and stored['T'][n]==T and np.array_equal(stored['F'][n],f,equal_nan=True) and np.array_equal(stored['x'][n],V.x[at])
      stat=pred[role+'_question'][at];assert j0==int(stat.argmax()) and c['feature']==FN[Q[j0][0]] and Q[j0][1]==c['cut'];q=np.asarray(c['pred']);e=np.asarray(c['rival']);fx=np.asarray(c['if_real']);assert np.allclose(q,pred[role+'_ef'][at,j0],atol=1e-6) and np.allclose(e,pred[role+'_views'][at,:,j0],atol=1e-6)
      dirchange=fx.min()<0<fx.max();both=dict(n=1,actual_different=int(delta!=0),terminal_tie_with_process_diff=int(delta==0 and np.any(np.isfinite(f)&(f!=0))),trigger=int(c['trigger']),conflict=int(e[0].argmax()!=e[1].argmax()),pivotal=int(dirchange),real_support_history=int(e[1,ev]>e[0,ev]),real_support_local=int(e[0,ev]>e[1,ev]),brier=float(((q-np.eye(3)[ev])**2).sum()),tv=float(.5*np.abs(e[0]-e[1]).sum()))
      tally('paid',key,**both)
      for typ,ok in [('rival_and_sign',c['trigger'] and dirchange and both['conflict']),('equal_score_real_diff',c['trigger'] and both['terminal_tie_with_process_diff'] and ev==1)]:
       if ok and key+'/'+typ not in examples:examples[key+'/'+typ]=dict(source=i,wave=j,history=k,root=y['root'],real_failure=rec[arm],test=c,B=bt,A=ba,C=bb,actual_value=float(f[Q[j0][0]]) if np.isfinite(f[Q[j0][0]]) else None,event=int(ev),difference=delta)
      costs+=sum(tra[x][4] for x in [y['ref']]+y['paths'])
     assert costs==cost.get(key+'/query_steps',0)
   else:
    ys={t:[] for t in modes};truth=[];fs=[];comp=[]
    for h,rr in enumerate(ex[k]):
     bt,_=real(V,h,-2,rr['ref']);values={};obs={};bl={}
     for op,rec in rr['actual'].items():
      a=int(op);bb,f=real(V,h,a,rec);values[a]=uof(bt,bb,int(z['g'][h]));obs[a]=f;bl[a]=bb
     for t,p in pcur.items():ys[t].append(values[p[h]])
     if ph in ('blind','trial'):
      assert set(values)==set(V.options[h]);cap=max(values.values());old=values[pcur['prior'][h]]
      for name,pc0 in pcur.items():
       y0=values[pc0[h]];di=y0-old;code=k+'/'+name;tally(ph,code,n=1,eligible=int(len(values)>1),proposed=int(pc0[h]!=pcur['prior'][h]),better=int(di>0),worse=int(di<0),net=di,opportunities=int(cap>old),reached_best_when_possible=int(cap>old and y0==cap),wrong_when_no_better=int(cap==old and di<0))
      if ph=='blind':
       for lft,rgt in [('aligned/shadow','scrambled/shadow'),('aligned/shadow','terminal/shadow'),('aligned/shadow','scalar/shadow'),('aligned/shadow','ordinary/shadow'),('aligned/ret','ordinary/ret')]:
        di=values[pcur[lft][h]]-values[pcur[rgt][h]];tally('pair_vs_pair',k+'/'+lft+':'+rgt,n=1,changed=int(pcur[lft][h]!=pcur[rgt][h]),net=di,better=int(di>0),worse=int(di<0))
        tg='supported' if di>0 else 'wrong'
        if lft=='aligned/shadow' and rgt=='scrambled/shadow' and di and k+'/whole_'+tg not in examples:examples[k+'/whole_'+tg]=dict(source=i,panel=j,root=rr['root'],goal=int(z['g'][h]),reference=bt,bits=bl,issued={n:int(v[h]) for n,v in pcur.items() if n in (lft,rgt,'prior')},values=values)
      for ii in V.of[h]:
       a,b=V.pairs[ii];truth.append(bt*16+bl[a]*4+bl[b]);fs.append(obs[a]-obs[b]);comp.append(cap>old)
    scores={t:sum(v) for t,v in ys.items()};assert scores==cmp[k]['score']
    if st=='audition':
     for role,b in cmp[k]['install'].items():
      tag=k+'/'+role;assert b==(scores[role+'/shadow']>scores[role+'/ret']);before=state[tag];state[tag]=mh['refs'][role+'/shadow'] if b else before;adopts.append([j,tag,b,before,state[tag]]);tally('installation',tag,tries=1,retained=int(b))
    if ph=='trial':
     for role in ('scalar','terminal','scrambled','aligned','ordinary'):assert opts[k+'/'+role]==max(('prior',role+'/ret',role+'/shadow'),key=scores.get)
    if ph=='blind':
     T=np.array(truth,int);f=np.array(fs);ii=np.arange(len(T));delta=UT[V.g,T];tie=delta==0;diff=np.any(np.isfinite(f)&(f!=0),axis=1);tally('actual_cells',k,cells=len(T),terminal_ties=int(tie.sum()),ties_with_different_measured_process=int((tie&diff).sum()),ties_different_final_bits=int((tie&(((T//4)%4)!=(T%4))).sum()))
     for role in ('scalar','terminal','scrambled','aligned','ordinary'):
      ds=pred[role+'_ds'];rr=delta!=0;correct=np.sign(ds)==np.sign(delta);key=k+'/'+role;tally('forecast',key,n=len(T),distinguishable=int(rr.sum()),correct=int((rr&correct).sum()),sqerr=float(np.sum((ds-delta)**2)))
      if role!='scalar':
       pt=pred[role+'_pt'];assert np.allclose(pt.sum(1),1,atol=2e-6) and np.allclose((pt*UT[V.g]).sum(1),ds,atol=2e-6);tally('forecast',key,nll=float(-np.log(np.maximum(pt[ii,T],1e-30)).sum()))
      if role in ('aligned','ordinary','scrambled'):
       tf=events(f,mh['questions'][role]);ef=pred[role+'_ef'];brier=((ef-np.eye(3)[tf])**2).sum(2);qs=tie&diff;tally('forecast',key,event_entries=int(tf.size),brier_sum=float(brier.sum()),tie_entries=int(tf[qs].size),brier_on_ties=float(brier[qs].sum()))
       if role=='aligned':assert mh['questions'][role]==mh['questions']['scrambled']
  assert used==set(tra)
 return dict(source=i,obs=dict(o),physical=co,examples=examples,adoptions=adopts,last=state)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=ROOT/('wire1' if w else 'run1');cfg=js(r/'start.json')['cfg'];end=js(r/'exit.json');assert end['complete'];d=r/'readout';d.mkdir();o=defaultdict(lambda:defaultdict(Counter));cost=Counter();ex={}
 with ProcessPoolExecutor(max_workers=min(5,len(cfg['sources']))) as pp:
  for v in pp.map(src,[(r,i,cfg,end['waves']) for i in cfg['sources']]):
   put(d/(str(v['source'])+'.json'),v);cost.update(v['physical'])
   for kind,q in v['obs'].items():
    for key,row in q.items():o[kind][key].update(row)
   for key,row in v['examples'].items():ex.setdefault(key,row)
 cs=Counter()
 for part in end['cost'].values():cs.update(part)
 assert cost==cs;put(d/'all.json',dict(metrics=dict(o),cost=cost,examples=ex))
if __name__=='__main__':main()

