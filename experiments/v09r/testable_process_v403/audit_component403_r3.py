"""Reconstruct each guarded micro-edit, its local outcome, and whole test from saved native observations. No learner imports."""
from pathlib import Path
from collections import Counter,defaultdict
import gzip,json,sys,numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def u(r,b,g):return -1 if r&~b else int(bool((b&~r)&g))
def label(a,b):return 0 if a is None or b is None else 2+int(a>b)-int(a<b)
def main():
 root=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();ex=j(root/'exit.json');assert ex['complete'];cfg=j(root/'start.json');S=cfg['cfg']['sources'];ph=cfg['phase'];rts=set();cnt=Counter();cost=Counter();up=Counter();summary=[]
 with gzip.open(out/'cases.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for d in sorted((q.parent for q in root.glob('[0-7]/*/usage.json'))):
   i=int(d.parent.name);w=int(d.name.split('_')[0]);dat=list(map(json.loads,gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8')));ct=Counter();uu=j(d/'usage.json');up.update(uu['up'])
   for k in 'UT':
    at={};raw={};ref={};st=defaultdict(dict);ed=[];key={}
    for t,l in enumerate(dat):
     if l[0]!=k:continue
     tag=l[2]
     if tag=='episode':o=dict(h=l[4],t=l[5],plan=l[6],bit=l[8],tr=l[9],sub=l[10]);raw[l[3]]=o;key[l[4],l[5],tuple(l[6])]=o;at[l[3]]=t;ct.update(episodes=1,steps=len(l[9]))
     elif tag=='edit':o=dict(h=l[4],t=l[5],plan=l[6],u=l[7],a=l[8],b=l[9],fire=l[10],bit=l[11],tr=l[12],sub=l[13]);raw[l[3]]=o;at[l[3]]=t;ed.append(o);ct.update(episodes=1,steps=len(l[12]),conditional_edits=1)
     elif tag=='ref':ref[l[3]]=l;at[l[3]]=t;ct.update(episodes=1,steps=len(l[6][8]),refs=1)
     elif tag in ('start','observed','issued','fact','issued_all','edit_questions','nominate','keep'):st[l[3]][tag]=(t,l)
    for z in j(d/(k+'_records.json')):
     h=z['h'];rt=z['rt'];g=z['g'];menu=z['menu'];lin=st[h];orig=raw[z['sid']];assert (i,k,rt) not in rts;rts.add((i,k,rt));cnt['normal']+=1;fail=not bool(orig['bit']&g)
     assert orig['bit']==z['bit'] and lin['start'][0]<at[z['sid']]<lin['observed'][0] and ('issued' in lin)==('j' in z)==fail
     if not fail:continue
     cnt['failure']+=1;rj=z['j'];t=z['tt'];dim=z['dim'];sg=z['sg'];rf,li,ri=z['first'];L,R=raw[li],raw[ri];check=lambda rs,si:u(ref[rs][6][7],raw[si]['bit'],g)
     assert lin['observed'][0]<lin['issued'][0]<min(at[v] for v in (rf,li,ri))<=max(at[v] for v in (rf,li,ri))<lin['fact'][0] and ref[rf][4:6]==[h,0] and L['plan']==menu[0] and R['plan']==menu[rj] and z['dy']==check(rf,ri)-check(rf,li)
     def state(o):return None if len(o['tr'])<=t else o['tr'][t][0][dim]
     assert z['seen']==label(state(R),state(L));ts=[tt for tt in range(4,min(t,len(R['sub']),len(L['sub']))) if R['sub'][tt]!=L['sub'][tt]];assert z['ts']==ts and ('alts' in z)==bool(ts)
     if not ts:continue
     cnt['eligible']+=1;cnt['multistep']+=len(ts)>1;cnt['sign_switched']+=sg!=z['prior_sign'];aa=z['alts'];assert [v['u'] for v in aa]==ts
     def proof(q,row,epoch,ids=(0,1,2,3)):
      rr=q['ref'];assert ref[rr][4:6]==[h,epoch] and ref[rr][6][4]==rt;values=[]
      for idx,sid,x,y in zip(ids,q['ids'],q['S'],q['Y']):
       r=raw[sid];assert r['h']==h and r['t']==epoch and state(r)==x and y==check(rr,sid) and r['tr'][:4]==orig['tr'][:4] and r['tr'][4][:2]==orig['tr'][4][:2];parent=0 if idx in (0,2) else rj;assert r['plan']==menu[parent]
       if idx>=2:
        u0,a0,b0=row['u'],row['a'],row['b']
        if idx==3:a0,b0=b0,a0
        assert [r['u'],r['a'],r['b']]==[u0,a0,b0]
       else:assert 'u' not in r
       values.append(y)
      return [at[rr],*[at[a] for a in q['ids']]]
     for row in aa:
      assert row['a']==L['sub'][row['u']] and row['b']==R['sub'][row['u']]
      if ph=='practice':
       assert len(row['tests'])==4
       for nn,test in enumerate(row['tests'],1):assert min(proof(test,row,nn))>lin['issued_all'][0]
     if ph=='practice':continue
     which=z['q'];nom=z['nom'];keep=z['kept'];ranks={n:np.asarray(v) for n,v in z['scores'].items()};assert which['factual']==int(ranks['factual'].argmax()) and which['structural']==int(ranks['structural'].argmax()) and which['same_scalar']==which['no_confirm']==which['whole_j_only']==which['factual'] and which['random']==z['draw'] and which['first']==0 and which['last']==len(ts)-1
     lq=lin['edit_questions'][0];ln=lin['nominate'][0];lk=lin['keep'][0];assert lin['fact'][0]<lq<ln<lk;gy={};costs={};novel={};novreq={};change={};prekeep={};delta={};values=[];details=[]
     for ri,row in enumerate(aa):
      if ri in which.values():
       qs=proof(row['tests'][0],row,1);assert lq<min(qs)<=max(qs)<ln
      else:assert not row['tests']
      vals=[]
      for ix,q0 in enumerate(row['future'],3):
       assert min(proof(q0,row,ix))>lk;v=q0['S'];g0=label(v[1],v[0]);su=label(v[2],v[0]);ne=label(v[1],v[3]);i0=q0['ids'];blend=any(all(raw[i0[j]]['tr']!=raw[i0[k0]]['tr'] for k0 in (0,1)) for j in (2,3));vals.append([int(g0==sg and su==sg and ne==sg),int(su==sg),int(ne==sg),int(g0==sg),int(None not in v),int(blend),int(su in (1,3) and su!=sg),int(ne in (1,3) and ne!=sg)])
      values.append(np.array(vals).mean(0).tolist());details.append(vals)
     for ix,ss in enumerate(z['oldids'],3):
      assert ref[ss[0]][4:6]==[h,ix] and all(raw[sd]['t']==ix and raw[sd]['plan']==m for sd,m in zip(ss[1:],menu))
     for n,ri in which.items():
      row=aa[ri];p,s=nom[n],keep[n];assert p in (1,2,3) and s in (0,p) and s==(p if z['value'][n]>0 else 0);prekeep[n]=p if z['prior_value'][n]>0 else 0;cl=proof(z['con'][n],row,2,(0,p));assert ln<min(cl)<=max(cl)<lk;delta[n]=z['con'][n]['Y'][1]-z['con'][n]['Y'][0]
      ff=row['future'];gy[n]=float(np.mean([q['Y'][s]-q['Y'][0] for q in ff]));novel[n]=sum(all(raw[q['ids'][s]]['tr']!=raw[ol]['tr'] for ol in old[1:]) for q,old in zip(ff,z['oldids']));novreq[n]=sum(all(raw[q['ids'][s]]['sub']!=raw[ol]['sub'] for ol in old[1:]) for q,old in zip(ff,z['oldids']));change[n]=sum(raw[q['ids'][s]]['tr']!=raw[q['ids'][0]]['tr'] for q in ff)
      pc=z['con'][n];tc=row['tests'][0];costs[n]=sum(len(ref[rr][6][8]) for rr in (rf,pc['ref'],tc['ref']))+sum(len(raw[sd]['tr']) for sd in (*z['first'][1:],*pc['ids'],*tc['ids']))
     assert nom['no_confirm']==nom['factual'] and keep['no_confirm']==prekeep['factual'];ds=dict(i=i,k=k,w=w,root=rt,g=g,menu=menu,j=rj,c=z['c'],dim=dim,t=t,sg=sg,first_sg=z['prior_sign'],seen=z['seen'],dy=z['dy'],ts=ts,actions=[[o['a'],o['b']] for o in aa],q=which,nom=nom,keep=keep,prekeep=prekeep,measured1=[evidence4(x['tests'][0]['S']) if x['tests'] else None for x in aa],measure_held=values,details=details,delta=delta,gain=gy,novel=novel,novreq=novreq,physical=change,cost=costs);f.write(json.dumps(ds,separators=(',',':'))+'\n');summary.append(ds)
    # Reconstruct guard/prefix against the original programme on every tape where parent was also run.
    for x in ed:
     b=key.get((x['h'],x['t'],tuple(x['plan'])))
     if b is None:cnt['edits_without_extra_parent_on_confirmation']+=1;continue
     t=x['u'];fire=len(b['sub'])>t and b['sub'][t]==x['a'];assert x['fire']==fire
     if fire:assert x['sub'][:t]==b['sub'][:t] and x['tr'][:t]==b['tr'][:t] and x['tr'][t][:2]==b['tr'][t][:2] and x['sub'][t]==x['b']
     else:assert x['sub']==b['sub'] and x['tr']==b['tr'] and x['bit']==b['bit']
     cnt['guard_checked']+=1;cnt['guard_fired']+=fire
   assert ct==Counter(uu['native']);cost.update(ct)
 stats=dict(n=cnt,cost=cost,up=up)
 if ph=='blind':
  stats['all']=summ(summary);stats['multiple']=summ([x for x in summary if len(x['ts'])>1]);stats['sources']={str(i):summ([x for x in summary if x['i']==i]) for i in S};stats['learnable_opportunity']=sum(int(np.ptp([z[0] for z in x['measure_held']])>0) for x in summary);stats['any_composite']=sum(max(y[5] for y in x['measure_held'])>0 for x in summary)
 (out/'evidence.json').write_text(json.dumps(stats,separators=(',',':')),encoding='utf8');print(ph,dict(cnt),dict(cost))
def evidence4(a):return [label(a[1],a[0]),label(a[2],a[0]),label(a[1],a[3])]
def summ(rows):
 if not rows:return {'n':0}
 roles=list(rows[0]['q']);out={}
 for n in roles+['uniform_expectation']:
  zz=np.array([np.mean(x['measure_held'],axis=0) if n=='uniform_expectation' else x['measure_held'][x['q'][n]] for x in rows]);o={'metrics':zz.mean(0).tolist(),'valid_parent_rate_ratio':float(zz[:,0].sum()/zz[:,3].sum()) if zz[:,3].sum() else None}
  if n!='uniform_expectation':
   o.update(gain=float(np.mean([v['gain'][n] for v in rows])),surgery_nominated=sum(v['nom'][n]>=2 for v in rows),surgery_kept=sum(v['keep'][n]>=2 for v in rows),kept_diff_vs_same_scalar=sum(v['keep'][n]!=v['keep']['same_scalar'] or (v['keep'][n]>=2 and v['q'][n]!=v['q']['same_scalar']) for v in rows),novel_terminal_paths=sum(v['novel'][n] for v in rows),novel_requested_paths=sum(v['novreq'][n] for v in rows),physical=sum(v['physical'][n] for v in rows),cost=float(np.mean([v['cost'][n] for v in rows])))
  out[n]=o
 return {'n':len(rows),'roles':out}
if __name__=='__main__':main()

