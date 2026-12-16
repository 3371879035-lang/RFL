"""Stored cross-task tests: recompute public trajectories, parent effects and admissions. No learner imports."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json,gzip,sys,numpy as np,csv
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def u(r,z,g):return -1 if r&~z else int(bool((z&~r)&g))
def delta(x):
 a=np.array(x);return [float(a.mean()),int((a>0).sum()),int((a<0).sum()),int((a==0).sum())]
def panel(path):
 i=int(path.parent.name);w,ph=path.name.split('_');d=list(map(json.loads,gzip.open(path/'paths.jsonl.gz','rt',encoding='utf8')));R=[];ct=Counter()
 for k in 'UT':
  raw={};ref={};idx={};pre={};ctx={}
  for n,s in enumerate(d):
   if s[0]!=k:continue
   tag=s[2]
   if tag=='episode':
    idx[s[3]]=n;raw[s[3]]={'h':s[4],'time':s[5],'p':s[6],'bit':s[8],'tr':s[9],'sub':s[10]};ct.update(episodes=1,steps=len(s[9]))
   elif tag=='edit':
    idx[s[3]]=n;raw[s[3]]={'h':s[4],'time':s[5],'p':s[6],'op':s[7:10],'fire':s[10],'bit':s[11],'tr':s[12],'sub':s[13]};ct.update(episodes=1,conditional_edits=1,steps=len(s[12]))
   elif tag=='ref':idx[s[3]]=n;ref[s[3]]=s;ct.update(episodes=1,refs=1,steps=len(s[6][8]))
   elif tag=='context':ctx[s[3]]=s
   elif tag=='before_task':pre[s[3]]=n,s
   elif tag=='tape':assert s[5]==4 and len(s[6])==64
   else:raise AssertionError(tag)
  for r in j(path/(k+'_cases.json')):
   h=r['h'];rt=r['root'];g=r['g'];m=r['menu'];es=r['edits'];p=r['picks'];pr,lock=pre[h];assert lock[4:]==[rt,g,m,es,p,r['draw']] and ctx[h][4:6]==[rt,g]
   vs={};ss={};effect={};fires={};nov={};neareq={};phys={};which={};steps={};ar0={};occ=[];assert set(z['donor'] for z in es).isdisjoint({rt})
   for t,run in zip((-1,0,1),r['outcomes']):
    rf=run['ref'];assert ref[rf][4:6]==[h,t] and ref[rf][6][4]==rt and min(idx[s] for s in [rf,*run['ids']])>pr;ids=run['ids'];ll=[raw[s] for s in ids];assert all(a['time']==t and a['h']==h for a in ll);assert run['Y']==[u(ref[rf][6][7],a['bit'],g) for a in ll]
    fire=[];unique=[];dif=[]
    assert len(ll)==7+len(es) and [v['p'] for v in ll[:7]]==m and all('op' not in a for a in ll[:7])
    for ed,a in zip(es,ll[7:]):
     b=ll[ed['p']];tm=ed['t'];assert a['p']==b['p'] and a['op']==[tm,ed['a'],ed['b']];f=len(b['sub'])>tm and b['sub'][tm]==ed['a'];assert a['fire']==f
     if f:assert a['sub'][:tm]==b['sub'][:tm] and a['tr'][:tm]==b['tr'][:tm] and a['tr'][tm][:2]==b['tr'][tm][:2] and a['sub'][tm]==ed['b']
     else:assert a['tr']==b['tr'] and a['sub']==b['sub'] and a['bit']==b['bit']
     fire.append(int(f));unique.append(int(all(a['tr']!=o['tr'] for o in ll[:7])));dif.append(int(a['tr']!=b['tr']))
    if ph=='practice':continue
    assert p['base']<7 and p['inherited']==0;assert p['parent_of_rich']==(es[p['rich']-7]['p'] if p['rich']>=7 else p['rich']);assert p['uniform']==(7+r['draw'] if es else p['base'])
    for n,s in p.items():
     y=run['Y'];v=es[s-7] if s>=7 else None;pn=v['p'] if v else s
     vs.setdefault(n,[]).append(y[s]);ss.setdefault(n,[]).append(int(bool(g&ll[s]['bit'])));effect.setdefault(n,[]).append(y[s]-y[pn]);fires.setdefault(n,[]).append(fire[s-7] if v else 0);nov.setdefault(n,[]).append(unique[s-7] if v else 0);phys.setdefault(n,[]).append(dif[s-7] if v else 0);neareq[n]=(v['support'] if v else None);steps.setdefault(n,[]).append(len(ll[s]['tr']))
    occ.append(dict(best_available=max(run['Y'][7:]) if es else None,best_parent=max(run['Y'][:7]),edit_superior=any(run['Y'][7+j]>run['Y'][v['p']] for j,v in enumerate(es)),edit_adverse=any(run['Y'][7+j]<run['Y'][v['p']] for j,v in enumerate(es))))
   R.append(dict(i=i,k=k,w=int(w),phase=ph,root=rt,g=g,menu=p,recipes=[[z['donor'],z['p'],z['t'],z['a'],z['b'],z['support']] for z in es],U=vs,S=ss,exact_parent=effect,fires=fires,novel=nov,physical=phys,sponsor=neareq,steps=steps,opportunity=occ))
 assert ct==Counter(j(path/'usage.json')['native']);return R,ct,Counter(j(path/'usage.json')['up'])
def summarize(R):
 if not R:return {'n':0}
 methods=R[0]['menu'];out={}
 for n in methods:
  U=[r['U'][n][0] for r in R];v=Counter()
  for r in R:
   z=r['menu'][n];v.update(chose_edit=int(z>=7),edit_fired=r['fires'][n][0],changed_trace_from_parent=r['physical'][n][0],new_vs_all_original=r['novel'][n][0],nearest_donor_was_rejected=int(z>=7 and not r['sponsor'][n]))
  out[n]=dict(decisions=v,utility=float(np.mean(U)),success=float(np.mean([r['S'][n][0] for r in R])),steps=float(np.mean([r['steps'][n][0] for r in R])),vs_base=delta([r['U'][n][0]-r['U']['base'][0] for r in R]),vs_exact_parent=delta([r['exact_parent'][n][0] for r in R]),vs_other_learned=delta([r['U'][n][0]-r['U']['struct'][0] for r in R]),fresh_suffix_vs_base=delta([np.mean(np.array(r['U'][n][1:])-r['U']['base'][1:]) for r in R]))
 return dict(n=len(R),has_recipe=sum(bool(r['recipes']) for r in R),natural_any_better_edit=sum(r['opportunity'][0]['edit_superior'] for r in R),natural_any_worse_edit=sum(r['opportunity'][0]['edit_adverse'] for r in R),methods=out)
def main():
 pr,tr,ad,bl,out,upstream=[P/s for s in sys.argv[1:7]];out.mkdir();S=j(pr/'start.json')['sources'];dec=j(ad/'decision.json');banks=j(pr/'banks.json');don={};verified=Counter()
 for i in S:
  lim=banks[str(i)]['waves']
  for w in range(lim):
   for k in 'UT':
    for r in j(upstream/str(i)/(f'{w:03}_practice')/(k+'_cases.json'))['samples']:
     if 'q' not in r:continue
     n='active';s=r['nom'][n]
     if s not in (2,3):continue
     ii=r['loc'][n];tm,a,b=r['actions'][ii];rec=(0 if s==2 else r['j'],tm,a if s==2 else b,b if s==2 else a,int(r['keep'][n]==s));assert (i,k,r['root']) not in don;don[i,k,r['root']]=rec;verified['actual_whole_nominees']+=1;verified['retained']+=rec[-1]
 assert verified['actual_whole_nominees']==sum(banks[str(i)]['total']['nominated_edits'] for i in S)
 result={};up={};use={};allr=[];sets=defaultdict(set)
 for ph,p in [('practice',pr),('trial',tr),('blind',bl)]:
  ee=j(p/'exit.json');assert ee['complete'];ds=sorted(q.parent for q in p.glob('[0-7]/*/usage.json'));ct=Counter();uu=Counter();current=[]
  with ProcessPoolExecutor(min(4,len(S))) as ex:
   for R,c,u0 in ex.map(panel,ds):
    ct.update(c);uu.update(u0)
    for r in R:
     ky=r['i'],r['k'];assert r['root'] not in sets[ky] and (*ky,r['root']) not in don;sets[ky].add(r['root'])
     for q in r['recipes']:assert tuple(q[1:])==don[(*ky,q[0])]
     if ph=='blind':
      for n in ('rich','struct'):assert r['menu']['admitted_'+n]==r['menu'][n if dec[f"{ky[0]}:{ky[1]}"][n]['admit'] else 'base']
    current.extend(R)
  calc=Counter()
  for t0 in ee['usage']:calc.update(t0['native'])
  assert calc==ct;up[ph]=uu;use[ph]=ct
  if ph!='practice':result[ph]=summarize(current);allr+=current
  if ph=='trial':
   for i in S:
    for k in 'UT':
     rs=[z for z in current if (z['i'],z['k'])==(i,k)]
     for n,dd in dec[f'{i}:{k}'].items():
      ds=[z['U'][n][0]-z['U']['base'][0] for z in rs];assert (len(rs),sum(ds),sum(x>0 for x in ds),sum(x<0 for x in ds),sum(ds)>0)==(dd['n'],dd['delta'],dd['wins'],dd['losses'],dd['admit'])
 B=[r for r in allr if r['phase']=='blind'];ex={}
 for sign,name in [(1,'edit_help'),(-1,'edit_hurt')]:
  z=next((r for r in B if sign*r['exact_parent']['rich'][0]>0),None)
  if z:ex[name]=z
 vals=dict(bank=verified,cost=use,upstream=up,groups=result,admitted={n:sum(z[n]['admit'] for z in dec.values()) for n in ('rich','struct')},source={str(i):summarize([v for v in B if v['i']==i]) for i in S})
 (out/'result.json').write_text(json.dumps(vals,separators=(',',':')),encoding='utf8');(out/'examples.json').write_text(json.dumps(ex,indent=2),encoding='utf8')
 with gzip.open(out/'recipients.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
  for r in allr:f.write(json.dumps(r,separators=(',',':'))+'\n')
 print('bank',verified,'blind',len(B),vals['admitted'],result['blind']['methods']['rich'])
if __name__=='__main__':main()
