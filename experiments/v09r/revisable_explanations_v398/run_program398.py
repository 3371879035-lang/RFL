from program398 import *
from concurrent.futures import ProcessPoolExecutor
import time,argparse
def putstage(f,k):V.write(f,['stage',k])
def run(args):
 i,C,r=args;W=V.World(i,C,r);d0=W.d;lib=V.js(V.LAST/'app1'/str(i)/'library.json');ip={k:V.init394(i,k)['augmented'] for k in K};th={k:V.Think(i,k,V.js(V.PRE/'fork2/start.json')['cfg']) for k in K};old={k:V.Route396(th[k],i,k,'ordinary') for k in K};ls={k:FeedbackPolicy(OLD/'second2'/str(i),k).later for k in K};mem={k:Memory() for k in K};question={k:Question() for k in K};total=Counter();chosen={}
 seq=[('cal','practice',j) for j in range(C['cal'])]+[('questions','practice',j+C['cal']) for j in range(C['study'])]+[('trial','trial',0)]+[('blind','blind',j) for j in range(C['blind'])]
 for stage,ph,j in seq:
  if stage=='trial':put(d0/'tested_library_before_trial.json',{k:m.candidates for k,m in mem.items()})
  cap=dict(cal=C['cal_n'],questions=C['pool'],trial=C['trial_n'],blind=C['hold_n'])[stage];Z,_,d,up,co=W.panel(ph,j,cap);cost=Counter({'up/'+n:int(v) for n,v in up.items()});cost.update(co);s={};info={};aq={};refs={};ss={};all1={};baseline={};due={};answer={};p1={};p2={};trial={};book={}
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fl,gzip.open(d/'references.jsonl.gz','xt',encoding='utf8',compresslevel=1) as rf:
   for k,z in Z.items():
    m=mem[k];m.prepare();b,oldrule=V.public_rule(z,lib[k],ip[k]);f=Branch(W,k,z,b,oldrule,th[k],old[k],fl,rf);rng=np.random.default_rng(C['seed']+i*1319+j*219+int(k=='T')*29);s[k]=(z,b,f,rng);info[k]=worlds(z,b,C,rng) if stage=='questions' else None;V.npz(d/(k+'_original_early.npz'),root=z['ids'],g=z['g'],b=b,reach=z['reach'])
   if stage=='cal':
    for k,(z,b,f,rng) in s.items():
     ds=openat(f,ls[k],z,b,range(len(b)));paid=actual(f,z,b,{h:range(5) for h in range(len(b))});rows=[]
     for h,rec0 in ds.items():
      B=f.B(h);y=getdelta(B['bit'],int(z['g'][h]),paid[h]);mem[k].add(int(z['ids'][h]),int(b[h]),int(z['g'][h]),rec0['x'],y);rows.append(dict(h=h,root=int(z['ids'][h]),x=rec0['x'],B=B,actual=paid[h]))
     ss[k]=rows
    put(d/'ordinary_randomized_programs.json',ss)
   elif stage=='questions':
    put(d/'paired_slate_before_any_outcomes.json',info)
    for k,(z,b,f,rng) in s.items():
     sp=info[k];pool=sp['src'];normal=actual(f,z,b,{h:[4] for h in pool});lst=[]
     for no,tic in enumerate(sp['tickets']):
      os=tic['options'];failed=[t for t in os if not normal[t['h']][4]['bit']&z['g'][t['h']]];fail=bool(failed) and (j+no)%4!=0
      t=failed[int(rng.integers(len(failed)))] if fail else os[tic['scheduled']];lst.append(dict(**t,why='failure' if fail else 'scheduled'))
     ss[k]=dict(ordinary={h:v[4] for h,v in normal.items()},picks=lst)
    put(d/'sources_chosen.json',ss);putstage(fl,'source')
    for k,(z,b,f,rng) in s.items():
     picks=ss[k]['picks'];ds=openat(f,ls[k],z,b,[o['h'] for o in picks]);pay=actual(f,z,b,{o['h']:range(5) for o in picks});src=[]
     for t in picks:
      h=t['h'];B=f.B(h);g=int(z['g'][h]);ya=getdelta(B['bit'],g,pay[h]);src.append(dict(h=h,B=B,actual=pay[h],x=ds[h]['x'],y=ya,program=top(ya)))
     all1[k]=src
    put(d/'donor_actual_and_first_witness_program.json',all1);putstage(fl,'first_witness')
    for k,(z,b,f,rng) in s.items():
     picks=ss[k]['picks'];dw=openat(f,ls[k],z,b,[o['w'] for o in picks]);paid=actual(f,z,b,{o['w']:{4,a['program']} for o,a in zip(picks,all1[k])});ask=[];partial=[]
     for n,(t,o,tic) in enumerate(zip(picks,all1[k],info[k]['tickets'])):
      w=t['w'];a0=o['program'];recw=dw[w];rw=paid[w].copy();nat=f.p[w,int(b[w])]['nat'];B=f.B(w);g=int(z['g'][w]);c=rw[4]['bit']
      if nat>=0:rw[nat]=rw[4]
      yw=getdelta(B['bit'],g,rw);P=recw['p'];av=[a for a in range(4) if a not in rw] if nat>=0 else [];frm=qfeatures(P,P['value'],B['bit'],c,o['y'],yw,nat,g,a0);rr=min(len(av)-1,int(tic['coin']*len(av))) if av else 0;idx={} if not av else dict(ground=max(av,key=lambda a:P['conditional'][a,c,B['bit']]),random=av[rr]);sc=question[k].score(frm)
      if av:idx['value']=av[rr] if tic['explore']<.25 or np.ptp(sc[av])==0 else max(av,key=lambda a:sc[a])
      partial.append(dict(w=w,B=B,actual=rw,x=recw['x'],y=[float(y) if np.isfinite(y) else None for y in yw]));ask.append(dict(w=w,available=av,indices=idx,x=frm,score=sc,ground=P['conditional'][:,c,B['bit']],old_labels=len(question[k].y)))
     baseline[k],due[k]=partial,ask
    put(d/'observed_first_witness.json',baseline);put(d/'new_literal_before_purchase.json',due);putstage(fl,'paid_question')
    for k,(z,b,f,rng) in s.items():
     picks=ss[k]['picks'];bought=actual(f,z,b,{o['w']:set(ask['indices'].values()) for o,ask in zip(picks,due[k]) if ask['indices']});options=[];rr=[]
     for t,src,wn,ask in zip(picks,all1[k],baseline[k],due[k]):
      w=t['w'];u=int(b[w]);g=int(z['g'][w]);gg=group(u,g);srcy=src['y'];first=np.array(wn['y'],float);xs,xw=src['x'],wn['x'];before,fl0,forced=mem[k].synth(gg,xs,srcy,xw,first)
      recipes=dict(before=before,keep=rec(np.zeros(5),np.zeros(5)),source=rec(srcy,srcy));bks={}
      for name in NAMES:
       aff=first.copy();bad=first.copy()
       if name in ask['indices']:
        a=ask['indices'][name];real=bought[w][a];bks[name]=real;aff[a]=V.uof(wn['B']['bit'],real['bit'],g)-V.uof(wn['B']['bit'],wn['actual'][4]['bit'],g);bad[a]=srcy[a]
       full,flat,cond=mem[k].synth(gg,xs,srcy,xw,aff);recipes[name]=full
       if name=='value':
        recipes['flat']=flat;recipes['conditional']=cond;recipes['wrong_answer']=mem[k].synth(gg,xs,srcy,xw,bad)[0]
      options.append(recipes);rr.append(bks)
     p1[k]=options;answer[k]=rr
    put(d/'new_literal_outcomes.json',answer);put(d/'frozen_programs_before_third_receipt.json',p1);putstage(fl,'third_receipt')
    for k,(z,b,f,rng) in s.items():
     picks=ss[k]['picks'];third=openat(f,ls[k],z,b,[o['t'] for o in picks]);nom=[];sel={}
     for t,programs in zip(picks,p1[k]):
      h=t['t'];dec=third[h];act={nm:view(rr,dec['x'])[0] for nm,rr in programs.items()};oo=pbest(dec['p']['value']);act['old_neural']=4 if oo==5 else oo;sel[h]=set(act.values());nom.append(dict(t=h,x=dec['x'],choices=act))
     p2[k]=nom
    put(d/'third_actual_receipt_and_submissions.json',p2);putstage(fl,'third_action')
    for k,(z,b,f,rng) in s.items():
     paid=actual(f,z,b,{row['t']:set(row['choices'].values()) for row in p2[k]});trial[k]=[{nm:paid[row['t']][a] for nm,a in row['choices'].items()} for row in p2[k]]
    put(d/'actual_third_policy_outputs.json',trial);putstage(fl,'third_grade')
    for k,(z,b,f,rng) in s.items():
     t0=ss[k]['picks'];exh=actual(f,z,b,{o['t']:range(5) for o in t0});lst=[]
     for z0,(t,programs,wish,tr0,qs,ans,src,wo) in enumerate(zip(t0,p1[k],p2[k],trial[k],due[k],answer[k],all1[k],baseline[k])):
      h=t['t'];g=int(z['g'][h]);rt=int(z['ids'][h]);B=f.B(h);delta=getdelta(B['bit'],g,exh[h]);before=view(programs['before'],wish['x'])[1];v=view(programs['value'],wish['x'])[1];gain=float(np.square(before[:4]-delta[:4]).mean()-np.square(v[:4]-delta[:4]).mean());idx=qs['indices'];gg=group(b[h],g)
      if idx:question[k].add(qs['x'][idx['value']],gain)
      for nm,rule in programs.items():
       if nm in ('value','ground','random','conditional','before'):
        mem[k].candidates[gg].append(dict(id=f'{j}.{z0}.{nm}',role=nm,rule=rule,test=[src['h'],wo['w'],rt],attained=float(delta[wish['choices'][nm]])))
      for nm in NAMES:
       if nm in ans:cost[k+'/'+nm+'/answers']+=1;cost[k+'/'+nm+'/question_steps']+=ans[nm]['steps']
      mem[k].add(rt,int(b[h]),g,wish['x'],delta);lst.append(dict(t=h,root=rt,B=B,actual=exh[h],gain=gain))
     question[k].fit();book[k]=lst
    put(d/'complete_third_grading_and_label.json',book)
   else:
    put(d/'admission_before_opening_targets.json',chosen);alltrial={}
    for k,(z,b,f,rng) in s.items():
     dw=openat(f,ls[k],z,b,range(len(b)));nom=[];elapsed={}
     for h,dr in dw.items():
      G=group(b[h],z['g'][h]);rs=mem[k].candidates.get(G,[]);nm={'natural':4,'old_r':f.p[h,int(b[h])]['resp'] if f.p[h,int(b[h])]['resp']>=0 else 4};q=pbest(dr['p']['value']);nm['neural']=4 if q==5 else q
      if stage=='trial':nm.update({v['id']:view(v['rule'],dr['x'])[0] for v in rs})
      else:
       by={v['id']:v for v in rs}
       for key,id0 in chosen[k].get(str(G),{}).items():nm[key]=nm[id0] if id0 in ('natural','old_r','neural') else view(by[id0]['rule'],dr['x'])[0]
       for key in ['selected','value_library','ground_library','random_library','before_library','conditional_library']:nm.setdefault(key,4)
      nom.append(dict(g=G,actual_receipt_x=dr['x'],commands=nm))
     alltrial[k]=nom
    put(d/'after_receipt_issued_before_any_trial_end.json',alltrial);putstage(fl,'held_actions')
    for k,(z,b,f,rng) in s.items():
     nom=alltrial[k];rb=actual(f,z,b,{h:set(t['commands'].values()) for h,t in enumerate(nom)});trial[k]=[{a:ob for a,ob in rb[h].items()} for h in range(len(b))]
    put(d/'tried_complete_actions.json',trial);putstage(fl,'held_grade')
    for k,(z,b,f,rng) in s.items():
     nom=alltrial[k];exh=actual(f,z,b,{h:range(5) for h in range(len(b))});sco=defaultdict(Counter);rows=[]
     for h,t in enumerate(nom):
      B=f.B(h);delta=getdelta(B['bit'],int(z['g'][h]),exh[h]);sco[t['g']].update({n:int(delta[a]) for n,a in t['commands'].items()});rows.append(dict(root=int(z['ids'][h]),B=B,actual=exh[h]))
     if stage=='trial':
      choices={}
      for G,cc in sco.items():
       rr=mem[k].candidates.get(G,[]);base=['natural','old_r','neural'];choices[str(G)]={'selected':max([*base,*[t['id'] for t in rr]],key=cc.get)}
       for role in ['value','ground','random','before','conditional']:choices[str(G)][role+'_library']=max(base+[t['id'] for t in rr if t['role']==role],key=cc.get)
      chosen[k]=choices
     book[k]=dict(rows=rows,tot=sco)
    put(d/'held_grading.json',book)
    if stage=='trial':put(d0/'whole_selection_before_blind.json',chosen)
   for k,(z,b,f,rng) in s.items():
    assert all(v is None for v in f.ss.values());cost.update(episodes=len(f.cache)+f.ref.n,steps=f.steps+f.ref.steps,acting=len(f.cache),reference=f.ref.n)
  put(d/'cost.json',dict(stage=stage,counts=cost));total.update(cost)
 put(d0/'end.json',dict(cost=total));return i
def main():
 p=argparse.ArgumentParser();p.add_argument('--wire',action='store_true');w=p.parse_args().wire;C=j(HERE/'run1/start.json')['cfg'];C.update(j(HERE/'program_contract.json'));r=HERE/('program_wire1' if w else 'program1');r.mkdir()
 if w:C.update(starts=C['pilot'],sources=[3],cal=2,study=3,cal_n=30,pool=45,pairs=2,trial_n=30,hold_n=35,blind=1,workers=1,phases={'practice':300,'trial':350,'blind':400})
 put(r/'start.json',dict(cfg=C,pinned={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ['learner398.py','program398.py','run_program398.py','program_contract.json']}));t=time.monotonic();done=False
 try:
  with ProcessPoolExecutor(max_workers=C['workers']) as pool:
   for i in pool.map(run,[(i,C,r) for i in C['sources']]):print('source',i,flush=True)
  done=True
 finally:put(r/'exit.json',dict(complete=done,seconds=time.monotonic()-t))
if __name__=='__main__':main()
