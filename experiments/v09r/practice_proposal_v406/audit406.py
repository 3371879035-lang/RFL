"""Read executed episodes and issue/lock order, never simulator predictions."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean
import json,gzip,sys
P=Path(__file__).resolve().parent
N=('local','history','uniform','archive')
def j(f):return json.loads(f.read_bytes())
def J(ref,bit,g):
 lost=int(bool(ref&~bit));return int(not lost and bool((bit&~ref)&g))-lost,int(bool(bit&g))
def tri(x):return [sum(z>0 for z in x),sum(z<0 for z in x),sum(z==0 for z in x)]
def panel(d):
 rows=[];allc=Counter();native=Counter()
 with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:lines=list(map(json.loads,f))
 for k in 'UT':
  R={};F={};issue={};locked={};first={};idx={}
  for tm,z in enumerate(lines):
   if z[0]!=k:continue
   tag=z[2];sid=z[3]
   if tag=='episode':R[sid]=(z[4],z[5],z[6],None,z[8],z[9],z[10],False)
   elif tag=='edit':R[sid]=(z[4],z[5],z[6],z[7:10],z[11],z[12],z[13],z[10]);native['conditional_edits']+=1
   elif tag=='ref':F[sid]=(z[4],z[5],z[6][7],len(z[6][8]));native.update(episodes=1,refs=1,steps=len(z[6][8]));idx[sid]=tm;continue
   elif tag=='propose_all':issue[sid]=(tm,z);continue
   elif tag=='lock_all':locked[sid]=(tm,z);continue
   elif tag=='issue_first':first[sid]=tm;continue
   else:continue
   idx[sid]=tm;native.update(episodes=1,steps=len(R[sid][5]))
  for v in j(d/(k+'_cases.json')):
   h=v['h'];g=v['g'];fid,rid=v['first'];b=R[fid];fr=F[rid];assert b[:2]==fr[:2]==(h,-1) and first[h]<min(idx[fid],idx[rid]);f=not J(fr[2],b[4],g)[1];assert f==v['failed'];allc['ordinary']+=1;allc['failed']+=int(f)
   if not f:assert not (h in issue or h in locked);continue
   it,im=issue[h];lt,lm=locked[h];enc=v['variants'];assert max(idx[fid],idx[rid])<it<lt and im[4]==enc and lm[4]==v['kept']
   ok=[(t,a,z) for t,a in enumerate(b[6]) if t>=4 for z in range(4) if a!=z and (t!=4 or v['legal'][z])];assert v['opts']==len(ok)
   for s in N[:3]:assert enc[s][0]==v['base'] and tuple(enc[s][1:]) in ok
   def metric(quad,t):
    si,ri,ids=quad;base,ref=R[si],F[ri];assert base[:2]==ref[:2]==(h,t) and base[2]==b[2] and set(ids)==set(N)
    yy={'B':J(ref[2],base[4],g)};physical={};cost={};ztime=[idx[si],idx[ri]]
    for s in N:
     q=R[ids[s]];ztime.append(idx[ids[s]]);assert q[:2]==(h,t)
     if enc[s]:
      assert q[3]==enc[s][1:] and (s=='archive' or q[2]==b[2])
      if 'menu' in v:assert q[2]==v['menu'][enc[s][0]]
      if enc[s][0]==v['base']:
       tt,aa,bb=enc[s][1:];hit=tt<len(base[6]) and base[6][tt]==aa;assert hit==q[7]
       if hit:assert q[6][:tt]==base[6][:tt] and q[6][tt]==bb
       else:assert q[5:7]==base[5:7]
     else:assert q==base
     yy[s]=J(ref[2],q[4],g);physical[s]=int(q[5]!=base[5]);cost[s]=[2,1,len(q[5])+len(base[5]),ref[3]]
    assert (it<min(ztime) and max(ztime)<lt) if t==0 else lt<min(ztime)
    return yy,physical,cost
   y0,_,cost=metric(v['pilot'],0);keep={s:y0[s][0]>y0['B'][0] for s in N};assert keep==v['kept']
   out=[metric(a,t) for t,a in enumerate(v['future'],1)];assert len(out)==4
   mean_y={s:[fmean(a[s][ix] for a,_,_ in out) for ix in (0,1)] for s in ('B',*N)}
   rows.append(dict(i=int(d.parent.name),k=k,rt=v['rt'],base=v['base'],enc=enc,kept=keep,seen=v['seen'],pilot={a:list(x) for a,x in y0.items()},future=mean_y,path={s:fmean(m[s] for _,m,_ in out) for s in N},practice_cost=cost))
 assert native==Counter(j(d/'usage406.json')['native']);return rows,allc,native
def agg(R):
 def y(r,s,sel=False,axis=0):
  return r['future'][s if (not sel or r['kept'][s]) else 'B'][axis]
 def diff(s,ref,sel):return [y(r,s,sel)-y(r,ref,sel) for r in R]
 def item(s):
  d=[y(r,s)-y(r,'B') for r in R];pd=[y(r,s,True)-y(r,'B') for r in R]
  return dict(n=len(R),candidate_u=fmean(y(r,s) for r in R),candidate_goal=fmean(y(r,s,False,1) for r in R),candidate_gain_vs_B=fmean(d),candidate_vs_B_wlt=tri(d),after_u=fmean(y(r,s,True) for r in R),after_goal=fmean(y(r,s,True,1) for r in R),after_gain_vs_B=fmean(pd),after_vs_B_wlt=tri(pd),kept=sum(r['kept'][s] for r in R),effect_among_kept=tri([x for x,r in zip(d,R) if r['kept'][s]]),beneficial_but_not_kept=sum(x>0 and not r['kept'][s] for r,x in zip(R,d)),different_from_archive=sum(r['enc'][s]!=r['enc']['archive'] for r in R),unseen_goal_time_action_tuple=sum(r['enc'][s] is not None and r['seen'][s]==0 for r in R),mean_changed_trajectory=fmean(r['path'][s] for r in R),after_vs={a:dict(mean=fmean(diff(s,a,True)),wlt=tri(diff(s,a,True))) for a in N},raw_vs={a:dict(mean=fmean(diff(s,a,False)),wlt=tri(diff(s,a,False))) for a in N},cost=[sum(r['practice_cost'][s][ix] for r in R) for ix in range(4)])
 if not R:return {'n':0}
 return dict(n=len(R),B_u=fmean(y(r,'B') for r in R),B_goal=fmean(y(r,'B',False,1) for r in R),roles={s:item(s) for s in N},local_history_different=sum(r['enc']['local']!=r['enc']['history'] for r in R))
def main():
 run=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();ex=j(run/'exit.json');assert ex['complete'];C=Counter();D=Counter();seen=set();R=[]
 for f in sorted(run.glob('capture/*/*/usage406.json')):
  rows,c,d=panel(f.parent);C.update(c);D.update(d)
  for r in rows:
   key=r['i'],r['k'],r['rt'];assert key not in seen;seen.add(key)
  R+=rows
 E=Counter()
 for x in ex['workers']:E.update(x['native'])
 assert D==E
 z=dict(counts=C,native=D,fit_by_source={r['source']:r['examples'] for r in ex['workers']},results=agg(R),by_source={i:agg([r for r in R if r['i']==i]) for i in sorted({r['i'] for r in R})},capture_wall=ex['wall'])
 (out/'result.json').write_text(json.dumps(z,allow_nan=False,indent=2),encoding='utf8')
 with gzip.open(out/'roots.jsonl.gz','xt',encoding='utf8') as f:
  for r in R:f.write(json.dumps(r)+'\n')
 print(C,D)
if __name__=='__main__':main()

