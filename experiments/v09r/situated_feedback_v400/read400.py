"""Stored-data adjudication. No simulator, policy, optimizer or fresh trials."""
from pathlib import Path
import json,gzip,argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=Path(__file__).resolve().parent;MENU=['native','ordinary','early','one_late','first_only','open','live','shadow','firstdiv']
def j(p):return json.loads(p.read_bytes())
def write(p,o):
 with p.open('x',encoding='utf8') as f:json.dump(o,f,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=lambda a:a.tolist())
def lines(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for l in f:yield json.loads(l)
def u(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
def readpaths(d):
 raw={};seq=defaultdict(list);stage={};shadow={};begin={};issues={};ref={};Q={};R={}
 for ix,l in enumerate(lines(d/'paths.jsonl.gz')):
  tag,k,s=l[:3]
  if tag=='phase':stage[k]=s;seq[k].append(s);continue
  assert stage[k]==s
  if tag=='program':_,_,_,h,rt,tg,nm,e,static=l;begin[k,h,tg]=(ix,rt,nm,e,static);continue
  if tag=='issue':_,_,_,h,tg,t,o,a=l;issues[k,h,tg]=ix,t,o,a;continue
  if tag=='shadow':_,_,_,sid,h,req,did=l;shadow[k,sid]=(h,req,did);continue
  if tag=='investigate':continue
  if tag=='two_hypotheses':_,_,_,h,b,e,q,r,err,n=l;Q[k,h]=(ix,b,e,q,r,err,n);continue
  if tag=='revised_before_reserved':_,_,_,h,qids,val,w,before,after,t,a=l;R[k,h]=(ix,qids,val,w,before,after,t,a);continue
  assert tag=='finish';_,_,_,sid,h,rt,e,obj,y,tr,sub,details=l;assert (k,sid) not in raw and len(tr)==len(sub) and sub[4]==e and 0<=y<=3;assert all(0<=t[2]<=3 for t in tr)
  if obj[0]=='fixed':_,ft,fa=obj;dec=[ft,fa] if ft>=0 else None
  else:
   _,tg,nm,dec=obj;ii,rr,nn,ee,static=begin.pop((k,h,tg));assert ii<ix and rr==rt and nn==nm and ee==e
   if dec:
    ix2,t,o,a=issues.pop((k,h,tg));assert ii<ix2<ix and [t,a]==dec and tr[t][0]+[tr[t][1]]==o
   if static:assert dec==([static[0],static[1]] if 5<=static[0]<len(tr) else None)
   if nm in ('native','first_only','early') and static is None:assert dec is None
   if nm in ('old398','old399') and dec:assert dec[0]==5
   if details:
    for row in details:
     t,o,ask,did,ob2,ad2,aa,v,w,a,diff=row;assert o==tr[t][0]+[tr[t][1]] and ask==sub[t-1] and did==tr[t-1][2];expected=aa if (diff and v>1e-8 if nm=='firstdiv' else v>max(0,w)+1e-8) else -1;assert a==expected
    assert [row[0] for row in details]==list(range(5,5+len(details))) and dec==next(([row[0],row[9]] for row in details if row[9]>=0),None)
  assert all(sub[t]==(dec[1] if dec and t==dec[0] else tr[t][1]) for t in range(5,len(tr)))
  raw[k,sid]=dict(id=sid,h=h,rt=rt,e=e,obj=obj,end=y,tr=tr,sub=sub,details=details,ix=ix,stage=s,decision=dec)
 assert not begin and not issues
 for l in lines(d/'references.jsonl.gz'):
  if l[0]=='finished':
   _,sid,k,h,rt,tag,p,bit,tr,sub,did=l;assert tag=='reference' and did==[a[2] for a in tr[:len(did)]] and (k,sid) not in ref;ref[k,sid]=(h,rt,bit,len(tr))
 return raw,ref,shadow,Q,R
def one(args):
 i,r,C=args;home=r/str(i);ex=j(r/'exit.json');final=j(home/'selection_before_blind.json');M=defaultdict(Counter);total=Counter();examples={};seen={k:set() for k in ['U','T']};block={k:Counter() for k in seen};trials={k:Counter() for k in seen}
 for ph,num in [('practice',ex['waves']),('trial',C['trial_panels']),('blind',C['blind_panels'])]:
  for pan in range(num):
   d=home/f'{pan:03}_{ph}';raw,ref,shade,Q,R=readpaths(d);cost=Counter(j(d/'cost.json')['counts']);total.update(cost);used=set();usedref=set()
   assert (len(raw),sum(len(z['tr']) for z in raw.values()),len(ref),sum(z[3] for z in ref.values()),len(shade),sum(len(v[1]) for v in shade.values()))==(cost['runs'],cost['steps'],cost['reference'],cost['reference_steps'],cost['shadows'],cost['shadow_steps'])
   for k in ['U','T']:
    def inc(what,**kw):M[ph+'/'+k+'/'+what].update(kw)
    get=lambda s:j(d/(k+'_'+s+'.json'));v=get('division');ez=get('evidence');wr=get('executed_whole');roots=v['roots'];assert len(roots)==len(set(roots)) and not seen[k]&set(roots);seen[k].update(roots);assert not set(v['review'])&set(v['learning'])
    def rec(h,rid):
     z=raw[k,rid];used.add((k,rid));assert z['h']==h and z['rt']==roots[h] and v['legal'][h][z['e']];return z
    def base(h,refid):h0,rt,b,n=ref[k,refid];usedref.add((k,refid));assert (h0,rt)==(h,roots[h]);return b
    scores=Counter();cut=0;caseby={};surfs={}
    for row in wr['actual']:
     h=row['h'];b=v['b'][h];br=base(h,row['ref']);g=v['g'][h];values={};acts={};allraw={};inc('access',n=1)
     for nm,p in row['arms'].items():
      xx=rec(h,p['id']);values[nm]=u(br,xx['end'],g);assert xx['obj'][0]=='program' and xx['e']==p['e'] and p['late']==xx['decision'] and xx['stage']=='whole_programs';acts[nm]=[xx['e'],xx['decision']];allraw[nm]=xx
     nat=allraw['native'];assert acts['native']==[b,None]
     for nm,xx in allraw.items():
      if (k,xx['id']) in shade:
       _,sub,did=shade[k,xx['id']];assert sub==nat['sub'][:len(sub)] and did==[z[2] for z in nat['tr'][:len(sub)]];assert row['arms'][nm]['shadow_steps']==len(sub)
       for lv in xx['details']:
        t=lv[0];o2=nat['tr'][t][0]+[nat['tr'][t][1]] if t<len(nat['tr']) else None;ad=nat['tr'][min(t,len(nat['tr']))-1][2];assert lv[4:6]==[o2,ad] and lv[10]==(lv[1]!=o2 or lv[3]!=ad)
     assert len({acts[n][0] for n in ['live','open','shadow','firstdiv','first_only']})==1
     if 'mask' in acts:assert acts['mask']==acts['live'] and allraw['mask']['tr']==allraw['live']['tr']
     vals={n:x-values['native'] for n,x in values.items()};assert vals==row['gain'];scores.update(vals);caseby[h]=row
     for nm,dx in vals.items():
      xx=allraw[nm];la=xx['decision'];changed_late=bool(la and la[1]!=xx['tr'][la[0]][1]);inc('arm/'+nm,n=1,net=dx,help=int(dx>0),harm=int(dx<0),early_changed=int(xx['e']!=b),asked_late=int(la is not None),late_nonnominal=int(changed_late),two=int(xx['e']!=b and changed_late),steps=len(xx['tr']),shadow_steps=row['arms'][nm]['shadow_steps'])
     for n,m in [('live','open'),('shadow','live'),('shadow','mask'),('shadow','firstdiv'),('shadow','one_late'),('shadow','first_only'),('shadow','early'),('shadow','ordinary'),('shadow','old398'),('shadow','old399'),('live','ordinary'),('selected','ordinary'),('selected','native'),('retained','native'),('last_shadow','initial_shadow')]:
      if n not in vals or m not in vals:continue
      ch=acts[n]!=acts[m];dx=vals[n]-vals[m];phys=[z[2] for z in allraw[n]['tr']]!=[z[2] for z in allraw[m]['tr']];inc('paired/'+n+':'+m,n=1,actions=int(ch),actual_different=int(phys),net=dx,help=int(dx>0),harm=int(dx<0))
      if ph=='blind' and n in ('shadow','live') and m in ('open','mask') and dx:
       tg=k+'/'+n+':'+m+('/help' if dx>0 else '/harm');examples.setdefault(tg,dict(source=i,panel=pan,h=h,root=roots[h],g=g,reference=br,natural=nat['end'],modes=[m,n],commands=[acts[m],acts[n]],ends=[allraw[m]['end'],allraw[n]['end']],change=dx,live=allraw[n]['details'][-1] if allraw[n]['details'] else None))
    assert scores==wr['gains'] and set(caseby)==set(v['review'])
    if ph=='trial':trials[k].update(scores)
    if ph=='blind':assert all(c['arms']['selected']==c['arms'][final['selected'][k]] for c in caseby.values())
    if ph=='practice':
     block[k].update(scores);t=ez['training'];ordinary=t['ordinary'];rec0=t['tree'];h=rec0['h'];tree_rows=[rec0];ss=set(map(int,t['scouts']));oo={a['h'] for a in ordinary['rows']};assert h in ss and not ss&oo and not (ss|oo)&set(caseby)
     for h0,(rid,ridB,end) in t['scouts'].items():
      z=rec(int(h0),rid);base(int(h0),ridB);assert z['end']==end and z['e']==v['b'][int(h0)] and not z['decision']
     for a in ordinary['rows']:
      bb=base(a['h'],a['ref']);rr=rec(a['h'],a['actual']['id']);assert rr['stage']=='budget_matched_ordinary' and a['utility']==u(bb,rr['end'],v['g'][a['h']])
     arb=[z for (kk,s),z in raw.items() if kk==k and z['stage'] in ('ordinary_visible_then_choose','investigate')];orb=[z for (kk,s),z in raw.items() if kk==k and z['stage']=='budget_matched_ordinary'];assert len(arb)+len(ss)==len(orb)+len(oo)==t['credits']==ordinary['credits'];as0=sum(len(z['tr']) for z in arb)+sum(n for (kk,s),(hh,rr,bb,n) in ref.items() if kk==k and hh in ss);os0=sum(len(z['tr']) for z in orb)+sum(n for (kk,s),(hh,rr,bb,n) in ref.items() if kk==k and hh in oo);assert as0==t['steps'] and os0==ordinary['steps'];inc('practice',waves=1,paired=t['credits'],ordinary=ordinary['credits'],paired_steps=as0,ordinary_steps=os0,ordinary_sites=len(oo),investigated_failures=int(t['failure']))
     st=ez['admission']
     if st is not None:
      assert st['score']==block[k];maxn=max(MENU,key=block[k].get);assert st['winner']==maxn and st['adopted']==(block[k][maxn]>block[k]['retained']);inc('admissions',reviewed=1,adopted=int(st['adopted']));inc('adopted_modes',**{maxn:int(st['adopted'])});block[k].clear()
    else:tree_rows=ez['surfaces']
    for tr in tree_rows:
     h=tr['h'];bb=base(h,tr['ref']);b=tr['b'];g=v['g'][h];assert b==v['b'][h];only={};gr={};rawgr={}
     for ee,arm in tr['arms'].items():
      e=int(ee);orig=rec(h,arm['only']);assert orig['e']==e and orig['decision'] is None;only[e]=u(bb,orig['end'],g);gr[e]={};rawgr[e]={};assert set(map(int,arm['by_time']))==set(range(5,len(orig['tr'])))
      for tt,ids in arm['by_time'].items():
       tm=int(tt);gr[e][tm]=[];rawgr[e][tm]=ids;assert len(ids)==4
       for a,rid in enumerate(ids):
        z=rec(h,rid);assert z['e']==e and z['tr'][:tm]==orig['tr'][:tm] and z['tr'][tm][:2]==orig['tr'][tm][:2] and z['sub'][tm]==a and z['sub'][:tm]==orig['sub'][:tm];gr[e][tm].append(u(bb,z['end'],g)-only[e])
     if ph=='blind':assert set(only)==set(np.flatnonzero(v['legal'][h]))
     ub=only[b];early=max(only.values())-ub;late=max([0]+[y for ys in gr[b].values() for y in ys]);full=max([early]+[only[e]-ub+y for e,grid in gr.items() for ys in grid.values() for y in ys]);cros=[]
     for e,grid in gr.items():
      if e!=b:
       for tm,ys in grid.items():
        for a,dv in enumerate(ys):
         first=only[e]-ub;second=gr[b].get(tm,[0]*4)[a]
         if first<=0 and second<=0 and first+dv>0:cros.append([e,tm,a,first,second,first+dv])
     assert tr['opportunity']==dict(early=early,late=late,full=full,both_necessary=int(full>max(early,late)),joint_only=int(full>0 and max(early,late)<=0),crossover=cros)
     inc('opportunity',n=1,early=int(early>0),late=int(late>0),best_single=int(max(early,late)>0),full=int(full>0),strict_extra=int(full>max(early,late)),only_two=int(full>0 and max(early,late)<=0),specific_interaction=int(bool(cros)),upper=int(full),single_upper=int(max(early,late)))
     if ph=='blind':
      assert h in caseby
      for nm,p in caseby[h]['arms'].items():
       e=p['e'];dc=p['late'];act=caseby[h]['gain'][nm];actual=only[e]-ub+(gr[e][dc[0]][dc[1]] if dc else 0);assert actual==act<=full;sy=bool(dc and any(q[:3]==[e,*dc] for q in cros));inc('accessed/'+nm,n=1,hit=int(act>0),hit_max_nonzero=int(act==full and full>0),missed=int(full>0 and act<=0),joint_only_hit=int(act>0 and max(early,late)<=0),actual_nonadditive_benefit=int(sy))
      if cros and k+'/interaction' not in examples:examples[k+'/interaction']=dict(source=i,panel=pan,root=roots[h],b=b,best_single=max(early,late),full=full,witness=cros[0])
     c=tr['contrast']
     if c:
      q,rp=c['q'],c['r'];ix0,B,E,oq,orr,err,eno=Q[k,h];ix1,qids,qg,weights,before,after,rt,ra=R[k,h];assert ix0<ix1 and oq==q and orr==rp and qids==c['qids'] and E!=b and B==b and (q['t'],q['a'])!=(rp['t'],rp['a'])==(rt,ra)
      for p,ids,gains,stage in [(q,qids,c['qgain'],0),(rp,c['rids'],c['rgain'],1)]:
       assert ids==[rawgr[e][p['t']][p['a']] for e in [b,E]] and gains==[gr[e][p['t']][p['a']] for e in [b,E]];ix=raw[k,ids[1]]['ix'];assert (ix0<ix<ix1) if stage==0 else ix1<ix
      obs=qg[1]-qg[0];var=np.maximum(.005,np.array(err)/eno);p=-.5*(obs-np.array([0,q['d']]))**2/var-.5*np.log(var);w=np.exp(p-p.max());w/=w.sum();assert np.allclose(w,weights) and np.allclose(w,c['posterior']) and np.isclose(before,np.mean(rp['v'])) and np.isclose(after,w@rp['v']);true=c['rgain'][1];gain=true*(int(after>0)-int(before>0));inc('hypothesis',n=1,violates_additivity=int(obs!=0),held_violates=int(c['rgain'][0]!=true),before_sq=(true-before)**2,after_sq=(true-after)**2,changed_choice=int((after>0)!=(before>0)),net=gain,help=int(gain>0),harm=int(gain<0),weight_context=float(w[1]),forecast_changed=int(abs(before-after)>1e-8))
   assert set(raw)==used and set(ref)==usedref
 assert all(trials[k]==final['scores'][k] and final['selected'][k]==max(['retained']+MENU+['old398','old399'],key=trials[k].get) for k in seen)
 return dict(id=i,metrics=dict(M),cost=total,selected=final['selected'],examples=examples)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);r=P/ap.parse_args().run;C=j(r/'start.json')['cfg'];ex=j(r/'exit.json');assert ex['complete'];o=r/'readout';o.mkdir();M=defaultdict(Counter);cc=Counter();ee={};ss={}
 with ProcessPoolExecutor(max_workers=min(5,len(C['sources']))) as pool:
  for row in pool.map(one,[(i,r,C) for i in C['sources']]):
   write(o/(str(row['id'])+'.json'),row);cc.update(row['cost']);ss[row['id']]=row['selected']
   for k,v in row['metrics'].items():M[k].update(v)
   for k,v in row['examples'].items():ee.setdefault(k,v)
 chk=Counter()
 for v in ex['cost'].values():chk.update(v)
 assert cc==chk;write(o/'all.json',dict(metrics=dict(M),cost=cc,selected=ss,examples=ee));print(len(ss),cc['runs'],cc['reference'],cc['steps']+cc['reference_steps'],cc['shadow_steps'])
if __name__=='__main__':main()
