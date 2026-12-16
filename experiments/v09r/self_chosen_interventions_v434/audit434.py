from pathlib import Path
import sys,math,json,gzip,time
DIR=Path(__file__).resolve().parent;sys.setrecursionlimit(4000);sys.path.insert(0,str(DIR.parent/'intervention_questions_v433'))
import native433 as src, audit433 as au
from native434 import OUT,WINS,regular
import public434 as pb
from deploy434 import Ensemble,realize
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
def term(R,w,r,z,pair,stage,tn,lo,hi,base_lo,base_hi):
 b,lb=R[w,z[0]];rf,lr=R[w,z[1]];held=stage=='future434'
 assert base_lo<lb<base_hi and lo<lr<hi and lb<lr and b[2]=='episode' and rf[2]=='ref' and b[4:6]==rf[4:6]==[r['h'],tn] and b[1]==('future434' if held else 'scout434') and rf[1]==stage and set(z[2])==set(map(str,pair));rt=rf[6][7];bb=b[8];ps=src.programs(r['opts']);obs=[];yy=[];cost=au.steps(rf)
 goal=lambda e:int(bool(e&~rt&r['g']) and not(rt&~e));lost=lambda e:int(bool(rt&~e))
 for j in pair:
  v,lv=R[w,z[2][str(j)]];rule=[r['opts'][ix] for ix in ps[j]];assert lr<lv<hi and v[1]==stage and v[4:7]==b[4:7] and ((v[2]=='edit' and [v[7:10]]==rule) or (v[2]=='whole' and v[7]==rule))
  e=src.endbit(v);yy.append([goal(e)-goal(bb),lost(e)-lost(bb)]);obs.append(v);cost+=au.steps(v)
 bt,bs=src.tracepair(b);ms=[pb.proc(bt,bs,*src.tracepair(v)) for v in obs];gg,cc=np.asarray(yy).T;y=pb.ycode(gg,cc);assert np.array_equal(pb.VEC[y],np.asarray(yy).ravel())
 return y,4*ms[0]+ms[1],au.steps(b),cost,[b,*obs]
def clause(pair,r,axis):
 p=src.programs(r['opts']);pr=[set(),set(p[pair[0]]),set(p[pair[1]])];f=axis//2+1;other=3-f
 for large,small in ((f,0),(f,other),(other,f)):
  if pr[small]<pr[large] and len(pr[large]-pr[small])==1:
   idx=next(iter(pr[large]-pr[small]));return {'large':large,'small':small,'rule':r['opts'][idx],'side':f,'index':idx}
 return None
def cobs(spec,rows,y):
 g=spec['large'];s=spec['small'];lo,ls=src.tracepair(rows[s]);hi,hs=src.tracepair(rows[g]);t,fr,to=spec['rule'];u=next((j for j,(a,b) in enumerate(zip(ls,hs)) if a!=b),None);fire=t<len(ls) and ls[t]==fr;exact=(u==t and hs[t]==to) if fire else (u is None and ls==hs)
 v=np.r_[[0,0],pb.VEC[y]].reshape(3,2);dy=v[g]-v[s];return [int(fire),int(exact),pb.proc(lo,ls,hi,hs),*map(int,dy)]
def worker(i):
 fit=pb.read(DIR/'fit'/'done.json');paths=[DIR/'fit'/r['file'] for r in fit['selected']];hashes=[pb.sha(p) for p in paths];model=Ensemble(paths);B=src.loadall()[0];pc=Counter();fc=Counter();costs=Counter();out=[];ids=set()
 for w in range(WINS):
  for k in 'UT':
   fd=OUT/'capture'/str(i)/f'window_{w}_{k}';p=pb.read(fd/'prefix.json');z=pb.read(fd/'decisions.json');R0,M0,c0,T0=au.parse(fd/'prefix.jsonl.gz',k);R,M,c,T=au.parse(fd/'intervention.jsonl.gz',k);assert not set(R0).intersection(R);pc.update(c0);fc.update(c);ids.update(v['rt'] for v in p['rows'].values())
   tags=lambda nm:[(l,a[1:]) for l,a in M if a[0]==nm];assert tags('weights')[0][1]==[hashes];tickets={a[0]:(l,a[1],a[2]) for l,a in tags('predict_and_choose_before_interventions')};receipts={a[0]:(l,a[1]) for l,a in tags('per_branch_actual_receipts')};seal=tags('all_tickets_sealed')[0][0];lock,locks=tags('lock_all_before_held')[0];end=tags('end')[0][0];assert locks[0]==z['locked'] and set(tickets)==set(receipts)==set(z['sessions'])==set(z['locked'])=={e['u'] for e in p['eligible']}
   am={a[1]:(l,a[2]) for l,a in M0 if a[0]=='two_real_receipts'};begin=next(l for l,a in M0 if a[0]=='pre_two_ties');want=[]
   for u,(sv,pair,q) in p['screen'].items():
    r=p['rows'][u];wave=int(u.split(':')[0]);assert r['failed'] and r['base']==-1;obs=[]
    for t in (6,7):
     a,b,ed,bc=au.getparts(R0,wave,r,r[f't{t}'],pair[:1],t,f'tie{t}_433',begin,am[u][0]);obs.append([b,src.endbit(ed[0]),a[0][0]])
    assert obs==am[u][1]
    if obs[0][2]==obs[1][2]==0:want.append(u)
   assert want==[e['u'] for e in p['eligible']]
   for e in p['eligible']:
    u=e['u'];r=p['rows'][u];sv,pair,q=p['screen'][u];wave=int(u.split(':')[0]);tlock,preview,tk=tickets[u];tl,rawrec=receipts[u];assert tlock<seal<tl<lock<end;session=z['sessions'][u];saved=z['locked'][u];assert am[u][1]==e['two'] and e['root']==r['rt'] and e['g']==r['g'] and e['q']==q and e['pair']==pair
    older=R0[wave,r['first'][0]][0][9];ps=src.programs(r['opts']);cx,px=src.encode(older,r['g'],r['opts'],ps);xr,pa,ss=src.pack(r,cx,px,ps);esp=src.emb1(B,dict(root=xr,px=pa[:2],stats=ss,s=r['side19'],o=r['obs19'],inc=0));x=src.learn.feat(esp,r['g'],q,*e['two'][0][:2],*e['two'][1][:2]);np.testing.assert_allclose(x,e['x'],atol=1e-6,rtol=1e-6);assert np.array_equal(e['counts'],src.ledger(r,pair))
    rules=[[r['opts'][a] for a in ps[t]] for t in pair];features=[];bs=[];public_bits=[];SIDs=session['scouts'];assert len(set(SIDs))==5
    for di,sid in enumerate(SIDs):
     b,l=R[wave,sid];assert l<tlock and T[wave,r['h'],8+di][0]<l and b[1:3]==['scout434','episode'] and b[4:6]==[r['h'],8+di];features.append(pb.descriptor(*src.tracepair(b),b[8],r['g'],rules));public_bits.append(b[8]);bs.append(au.steps(b))
    assert public_bits==session['scout_bits']==preview['scout_bits'] and SIDs==preview['scouts'];un=src.public_coin(i,w,k,u,43423)%5;ot=(un+1+src.public_coin(i,w,k,u,43424)%4)%5;assert [un,ot]==[session['uniform'],session['other']]
    ex,tabs=model.ticket(x,features,un);assert ex==tk;di=ex['views']['chosen']['d'];assert ex['views']['uniform']['d']==un;ys={};ms={};fw={};cost={};before_c={};hyp={n:clause(pair,r,view['axis']) for n,view in tk['views'].items()}
    for jj in sorted({di,un,ot}):
     raw=session['trials'][str(jj)];assert raw[0]==SIDs[jj];y,m,bst,rest,rr=term(R,wave,r,raw,pair,'replay434',8+jj,seal,tl,-1,tlock);assert rawrec[str(jj)]==[y,m] and bst==bs[jj];ys[jj]=y;ms[jj]=m;cost[jj]=rest;ty=pb.VEC[y];fw[jj]=[ty[0]-ty[1],ty[2]-ty[3]]
     for n,v in tk['views'].items():
      if v['d']==jj and hyp[n] is not None:before_c[n]=cobs(hyp[n],rr,y)
    cc=realize(tk,tabs,[ys[di],ms[di]],'chosen');ur=realize(tk,tabs,[ys[un],ms[un]],'uniform');assert cc==saved['chosen'] and ur==saved['uniform'];ac=dict(chosen=cc['act'],uniform=ur['act'],chosen_terminal=cc['term_act'],no_pair=tk['prior_act'],ordinary_chosen=regular(e['counts'],[fw[di]]),ordinary_uniform=regular(e['counts'],[fw[un]]),ordinary_two=regular(e['counts'],[fw[un],fw[ot]]));assert ac==saved['acts'] and tk['prior']==saved['prior']
    held=[];wcost=0;hc={name:[] for name in before_c}
    for t,raw in enumerate(session['held'],24):
     y,m,cb,cz,rr=term(R,wave,r,raw,pair,'future434',t,lock,end,lock,end);assert lock<T[wave,r['h'],t][0]<end;held.append(y);wcost+=cb+cz
     for name in hc:hc[name].append(cobs(hyp[name],rr,y))
    assert len(held)==32;price=dict(chosen=sum(bs)+cost[di],uniform=sum(bs)+cost[un],ordinary_two=bs[un]+cost[un]+bs[ot]+cost[ot],scout_only=sum(bs));costs.update(physical_trials=sum(bs)+sum(cost.values()),physical_held=wcost)
    for n in hc:hyp[n].update(probe=before_c[n],future=hc[n])
    short={n:{kk:vv for kk,vv in j0.items() if kk not in ('acts','terminal_acts','p_y')} for n,j0 in tk['views'].items()}
    out.append(dict(i=i,w=w,k=k,u=u,root=e['root'],sv=sv,g=e['g'],pair=pair,two=e['two'],scout_bits=public_bits,unique_scout_features=len(np.unique(np.array(features,dtype='f2'),axis=0)),other=ot,info=tk['info_matrix'],views=short,all_receipts=rawrec,locked=saved,clauses=hyp,price=price,held=held,held_steps=wcost,chronology=[tlock,seal,tl,lock,end]))
 ex=pb.read(OUT/f'exit_{i}.json');assert pc==Counter(ex['prefix']) and fc==Counter(ex['post']) and fc['steps']==sum(costs.values())
 f=OUT/f'verified_{i}.json.gz'
 with gzip.open(f,'xt',encoding='utf8') as fh:fh.write(src.encode_json(out))
 np.savez_compressed(OUT/f'roots_{i}.npz',ids=np.asarray(sorted(ids),'i8'));return dict(i=i,n=len(out),sha=pb.sha(f),prefix=pc,post=fc,work=costs)
if __name__=='__main__':
 assert pb.read(OUT/'exit.json')['complete'];t=time.monotonic()
 with ProcessPoolExecutor(8) as pp:rr=list(pp.map(worker,range(8)))
 history=np.unique(np.concatenate([np.load(p)['ids'] for p in (DIR/'data').glob('*.npz')]));root=np.unique(np.concatenate([np.load(OUT/f'roots_{i}.npz')['ids'] for i in range(8)]));prev=np.unique(np.concatenate([np.load(src.ROOT/f'roots_{i}.npz')['ids'] for i in range(8)]));assert not np.intersect1d(root,np.r_[history,prev]).size
 pb.write(OUT/'audit.json',dict(complete=True,roots=len(root),history=len(history),previous_field=len(prev),overlap=0,workers=rr,seconds=time.monotonic()-t,code=pb.sha(Path(__file__))))
