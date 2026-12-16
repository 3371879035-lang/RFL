"""Rebuild the learner's questions, directional evidence and amended actions from native receipts, without new trials."""
from read391 import js,write,dat,gz,E
from program391 import Program,livefeatures,PRE_NAMES
from scope_rule391 import rules,walk,effective,responses,export
from concurrent.futures import ProcessPoolExecutor
from collections import Counter,defaultdict
import numpy as np,argparse
def score(b,z,g):return -1 if b&~z else int(bool(z&(~b)&g))
def check(args):
 i,src,p,w=args;src=src/str(i);s=p/str(i);f=js(src/'frozen.json');ad=js(src/'adopt.json')
 md={k:Program.load(f[k]['current_live']) for k in 'UT'};kept={k:Program.load(f[k]['retained_live']) for k in 'UT'};rs={k:rules(md[k]) for k in 'UT'}
 assert {k:{str(n):v for n,v in z.items()} for k,z in rs.items()}==js(s/'generated_hypotheses.json')
 hist={k:{} for k in 'UT'};pick={};project={};cases={};physical=Counter();S=defaultdict(Counter);D=defaultdict(Counter);C=defaultdict(Counter);dist=defaultdict(Counter);edges=defaultdict(Counter)
 for ph,num in [('practice',2 if w else 6),('trial',1),('blind',1 if w else 2)]:
  for j in range(num):
   b=s/f'{j:03}_{ph}';F=dat(b/'before_any_probe.npz');e=js(b/'evidence_before.json');assert e=={k:export(v) for k,v in hist.items()}
   p0=js(b/'tests_and_ordinary_before_terminal.json');q=p0['questions'];ev=js(b/'test_feedback.json');assert len(q)==len(ev)
   pf={tuple(ky):(o,sub,exe) for ky,o,sub,exe in gz(b/'new_observations.jsonl.gz')};N={tuple(ky):(z,tr,rc) for ky,z,tr,rc in gz(b/'native_routes.jsonl.gz')};V=dat(b/'ordinary_final_bits.npz');required=set();cc=defaultdict(list)
   physical.update(prefixes=len(pf),pre_steps=sum(len(x[1]) for x in pf.values()),routes=len(N),steps=sum(len(x[1]) for x in N.values()))
   for ky,(z,tr,rc) in N.items():
    o,sub,exe=pf[ky[:-1]];assert len(rc)>=4 and o[:4]==[v[0]+[v[1]] for v in tr[:4]] and sub==[v[1] for v in rc[:4]] and exe==[v[2] for v in rc[:4]]
    if len(o)==5:assert tr[4][0]+[tr[4][1]]==o[4] and rc[4][1]==effective(ky[-1],o[4][9])
    else:assert len(tr)==4 and ky[-1]==-1
   for k in 'UT':
    t=k+'_';ky=F[t+'ky'];g=F[t+'g'];ab=F[t+'ab'];first=md[k].start(F[t+'pre'][:,0])[0];ref=F[t+'main_first'];assert (first==F[t+'first']).all()
    assert (ref==(0 if ad[k]=='reference' else (md[k] if ad[k]=='raw_live' else kept[k]).start(F[t+'pre'][:,0])[0])).all()
    ctx={};items=list(zip(F[t+'item_h'],F[t+'item_a'],F[t+'item_pre']))
    live_x=[];live_o=[];live_nm=[];live_key=[]
    for h,a,x in items:
     key=tuple(ky[h])+(a,);o,sub,exe=pf[key];ctx[h,a]=(key,{},-1,-1,-1)
     if len(o)==5:
      ob=livefeatures(o[3],o[4],sub[3],exe[3]);live_x.append(x);live_o.append(ob);live_nm.append(o[4][9]);live_key.append((h,a,key))
    if live_key:
     X=np.array(live_x);O=np.array(live_o);nm0=np.array(live_nm);arr=np.ones(len(X),bool);orig=md[k].respond(X,O,arr,nm0)[0];ret=kept[k].respond(X,O,arr,nm0)[0]
     for (h,a,key),x,o,nm,v,r in zip(live_key,X,O,nm0,orig,ret):ctx[h,a]=(key,walk(md[k],np.r_[x,o]),int(v),int(r),int(nm))
    def actual(h,a,r):
     prefix,_,_,_,nom=ctx[h,a];z=prefix+(-1 if nom<0 or r==nom else r,);required.add(z);return N[z]
    od=p0['ordinary'][k];assert [v['h'] for v in od]==F[t+'ordinary'].tolist()
    for row in od:
     h=row['h'];a=int(ab[h,first[h]]);a0=int(ab[h,ref[h]]);aa,P,orig,_,nom=ctx[h,a];r,v,side=responses(P,orig,nom,rs[k],hist[k]);assert v==row['v'] and side==row['side']
     main= -1 if ad[k]=='reference' else ctx[h,a0][2 if ad[k]=='raw_live' else 3];plans=dict(raw=[a,r[0]],learned=[a,r[1]],pooled=[a,r[2]],child=[a,r[3]],main=[a0,main],base=[int(ab[h,0]),-1])
     if ph=='blind':plans.update(selected=plans[pick[k]],project=plans[project[k]])
     assert plans==row['plans'];base=actual(h,*plans['base'])[0];outs={m:actual(h,*z)[0] for m,z in plans.items()};zz={m:score(base,z,int(g[h])) for m,z in outs.items()}
     for m,y in zz.items():
      assert outs[m]==V[t+m][h];cc[k+'/'+m].append(y);delta=y-zz['raw'];changed=plans[m]!=plans['raw'];D[ph+'/'+k+'/'+m].update(n=1,net=y,adv=delta,better=delta>0,worse=delta<0,changed=changed,covered=v>=0)
     dt=zz['learned']-zz['pooled'];C[ph+'/'+k+'/local_minus_pooled'].update(n=1,changed=plans['learned']!=plans['pooled'],better=dt>0,worse=dt<0,net=dt)
     if ph=='blind' and (zz['learned']!=zz['raw'] or dt!=0):cases.setdefault(k+('/helped' if zz['learned']>zz['raw'] else '/hurt' if zz['learned']<zz['raw'] else '/scope_only'),dict(i=i,panel=j,root=row['root'],node=v,side=side,rule=rs[k][v],prior=orig,plans=plans,base=base,outs=outs,utilities=zz))
    for zz,ee in zip(q,ev):
     if zz['k']!=k:continue
     h=zz['h'];v=zz['node'];hyp=rs[k][v];assert int(F[t+'root'][h])==zz['root']==ee['root'] and [hyp['a'],hyp['b']]==zz['answers'] and zz['field']==hyp['observable'] and zz['cut']==hyp['cut']
     assert zz['pred']==[hyp['left_delta'],hyp['right_delta']];base=actual(h,zz['ref'],-1)[0];ds=[];gg=int(g[h]);assert gg==zz['g']
     for side,a in enumerate(zz['early']):
      key,P,incoming,_,nom=ctx[h,a];assert P[v]==side and incoming==zz['incoming'][side]
      x,y=zz['answers'];assert effective(x,nom)!=effective(y,nom);oa,ob=actual(h,a,x),actual(h,a,y);assert [oa[0],ob[0]]==ee['ends'][side] and [oa[2][4][2],ob[2][4][2]]==ee['execution'][side];ya,yb=[score(base,t0[0],gg) for t0 in (oa,ob)];dt=(ya-yb)*(1 if side==0 else -1);ds.append(dt)
      if ph=='practice' and incoming in (x,y):
       key0=(v,side,incoming);n,total=hist[k].get(key0,(0,0));hist[k][key0]=(n+1,total+((yb-ya) if incoming==x else (ya-yb)))
     assert ee['base']==base and ee['d']==ds;dl,dr=ds;tag=ph+'/'+k;edge=tag+'/'+hyp['kind']
     S[tag].update(n=1,both_positive=min(ds)>0,both_negative=max(ds)<0,both_zero=ds==[0,0],any_counterexample=min(ds)<0,opposed=dl*dr<0,aggregate_positive=dl+dr>0,aggregate_negative=dl+dr<0,aggregate_zero=dl+dr==0,both_execution_distinct=all(a!=b for a,b in ee['execution']))
     dist[tag][str((dl,dr))]+=1;edges[edge][hyp['observable']]+=1
    if ph=='trial':
     yy={m:sum(cc[k+'/'+m]) for m in ('learned','main','raw')};pick[k]='learned' if yy['learned']>yy['raw'] else 'raw';project[k]='learned' if yy['learned']>max(yy['raw'],yy['main'],0) else 'main'
   assert required==N.keys()
  if ph=='practice':assert js(s/'learned_revisions.json')=={k:export(v) for k,v in hist.items()}
  if ph=='trial':assert js(s/'whole_choice.json')==dict(local=pick,project=project)
 old=js(s/'summary.json')
 for tag,m in S.items():
  for k in ('n','both_positive','both_negative','both_zero','aggregate_positive','aggregate_negative','both_execution_distinct'):assert m[k]==old['tests'][tag][k]
 for tag,m in D.items():
  for k in ('n','net','better','worse','changed','covered'):assert m[k]==old['ordinary'][tag][k]
 assert physical['routes']==sum(old['cost'][ph+'/terminal_routes'] for ph in ('practice','trial','blind'))
 return dict(i=i,tests=S,actions=D,scope=C,directions=dist,fields=edges,physical=physical,cases=cases)
def main():
 a=argparse.ArgumentParser();a.add_argument('--wire',action='store_true');w=a.parse_args().wire;p=E/('intervene_wire1' if w else 'intervene1');src=E/('wire1' if w else 'run1');assert js(p/'exit.json')['complete'];o=p/'readout';o.mkdir();out={nm:defaultdict(Counter) for nm in ('tests','actions','scope','directions','fields')};co=Counter();ex={}
 with ProcessPoolExecutor(max_workers=4) as pool:
  for x in pool.map(check,[(i,src,p,w) for i in js(p/'start.json')['cfg']['sources']]):
   write(o/f"source_{x['i']}.json",x);co.update(x['physical'])
   for m,d in out.items():
    for nm,c in x[m].items():d[nm].update(c)
   for nm,e in x['cases'].items():ex.setdefault(nm,e)
 write(o/'summary.json',dict(**out,physical=co,cases=ex))
if __name__=='__main__':main()
