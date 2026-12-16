from pathlib import Path
import os,sys
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
P=Path(__file__).resolve().parent;V8=P.parent;sys.path.insert(0,str(V8));sys.path.insert(0,str(V8.parent/'sleep_lessons_v407'))
from audit407 import j,sha,write,reconstruct,uc,nsteps
from portable408 import Policy
from leave408 import Gate,empirical
from collections import Counter,defaultdict
import json,gzip,numpy as np
from concurrent.futures import ProcessPoolExecutor
def check(args):
 out,i,meta=args;pols={k:Policy(V8/'feedback408',i,k) for k in 'UT'};gs={};sums=defaultdict(Counter);pairs=defaultdict(Counter);ct=Counter();nc=Counter();dc=Counter();seen=set()
 for k in 'UT':
  md=out/'models'/str(i);hashes=j(md/(k+'_history_hash.json'));origin=V8/'formal1'/'capture'/str(i)
  assert all(n.endswith('_trial') and sha(origin/n/(k+'_cases.json'))==d for n,d in hashes.items())
  with np.load(md/(k+'.npz')) as f:
   assert np.allclose(f['w'],np.linalg.solve(f['A'],f['b']));gs[k]=Gate(f['w'],f['mean'])
 for d in sorted((out/'capture'/str(i)).glob('*_blind')):
  paths={};marks={};cts=Counter();roots=j(d/'cards.json')
  with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
   for ix,row in enumerate(f):
    v=json.loads(row);k,stage,tag=v[:3]
    if tag in ('episode','ref','edit'):
     assert (k,v[3]) not in paths;paths[k,v[3]]=v,ix;cts['episodes']+=1;cts['steps']+=nsteps(v);cts['conditional_edits']+=tag=='edit';cts['refs']+=tag=='ref'
    elif tag in ('issue_B','query','first_nom','second_nom','lock'):marks[k,v[3],tag]=v,ix
  assert cts==Counter(j(d/'usage.json')['native']);ct.update(cts)
  for k in 'UT':
   W=pols[k].prepare(roots[k]);assert len(set(roots[k]))==16
   for r in j(d/(k+'_cases.json')):
    h=r['h'];g=r['g'];rt=r['rt'];start=86140800000 if out.name.startswith('wire') else 83140800000;assert start<=rt<start+6500000 and (k,rt) not in seen;seen.add((k,rt));nc['ordinary']+=1;nc['failed']+=r['failed']
    bb,bi=paths[k,r['first'][0]];rr,ri=paths[k,r['first'][1]];assert bb[4:6]==rr[4:6]==[h,-1] and r['failed']==(not bool(bb[8]&g)) and marks[k,h,'issue_B'][1]<min(bi,ri)
    if 'q' not in r:assert (k,h,'query') not in marks;continue
    nc['eligible']+=1;o=r['opts'];q=r['q'];p=pols[k].begin_failure(W,bb[9],g,o);assert p.q==q and len(set(map(tuple,o)))==4 and all(bb[10][t]==old for t,old,new in o)
    mq,iq=marks[k,h,'query'];ma,ia=marks[k,h,'first_nom'];mb,ib=marks[k,h,'second_nom'];ml,il=marks[k,h,'lock'];assert max(bi,ri)<iq<ia<ib<il and mq[4:]==[o,q]
    def trip(t,ids,lo,hi):
     b,bx=paths[k,ids[0]];rf,rx=paths[k,ids[1]];assert b[4:6]==rf[4:6]==[h,t] and lo<bx<hi and lo<rx<hi;y={};steps={}
     for jj,ei in ids[2].items():
      e,ex=paths[k,ei];assert lo<ex<hi;y[jj]=reconstruct(b,rf,e,o[int(jj)],g);steps[int(jj)]=nsteps(b)+nsteps(rf)+nsteps(e)
     return y,steps,[int(bool(b[8]&g)),uc(b[8],rf[6][7],g)]
    o0,s0,_=trip(0,r['diag'],iq,ia);o1,s1,_=trip(1,r['first_trial'],ia,ib);o2,s2,_=trip(2,r['second_trial'],ib,il)
    assert r['o0']==o0[str(q)] and o1==r['o1'] and o2==r['o2']
    a=p.after_diagnostic(r['o0']);b=p.after_first_whole(o1[str(a)]);m=p.after_second_whole(o2[str(b)]);score={t:float(p.scores()[t]) for t in (a,b)};old=r['old']
    post=p.case.p[q,:,r['o0'][0]];pi=post[0]/sum(post);vold=p.case.v@np.asarray([pi,1.-pi]);vold[q]=(vold[q]+r['o0'][1])/2
    assert old==int(np.argmax(vold)) and a==r['a'] and b==r['b'] and ma[4:]==[a,old] and mb[4:]==[b,old]
    ck={str(t):v for t,v in score.items()};assert all(abs(v-r['scores'][t])<2e-10 for t,v in ck.items())
    decisions,x=gs[k].select(g,o,q,r['o0'],a,o1[str(a)],b,o2[str(b)],score,m);decisions['old_repeat']=old if o1[str(old)][1]+o2[str(old)][1]>0 else -1
    assert decisions==r['keep']==ml[4] and abs(x-r['adv'])<2e-10 and abs(x-ml[5])<2e-10
    Y=[];G=[];B=[]
    for t,f in enumerate(r['future'],3):
     y,_,ba=trip(t,f['ids'],il,10**16);assert y==f['y'] and ba==f['base'] and set(y)==set('0123');Y.append([y[str(i)][1] for i in range(4)]);G.append([y[str(i)][2] for i in range(4)]);B.append(ba)
    assert len(Y)==8;Y=np.mean(Y,axis=0);G=np.mean(G,axis=0);B=np.mean(B,axis=0);vals={};dg={}
    for role,c in decisions.items():
     u=0. if c<0 else float(Y[c]);gd=0 if c<0 else G[c];g1,b1=(old,old) if role=='old_repeat' else (a,b);assert c in (-1,g1,b1);v=sums[role];v.update(n=1,gain=u,goal=B[0]+gd,utility=B[1]+u,keep=int(c>=0),help=int(u>0),harm=int(u<0),kept_tie=int(c>=0 and u==0),steps=s0[q]+s1[g1]+s2[b1]);vals[role]=u;dg[role]=gd
    dc['opportunity']+=int(max(Y)>0);dc['disagree']+=decisions['model']!=decisions['empirical'];me=vals['model']-vals['empirical'];dc['model_wins']+=int(me>0);dc['empirical_wins']+=int(me<0);dc['same_return']+=int(me==0)
    dc['situated_took_model_in_disagreement']+=int(decisions['model']!=decisions['empirical'] and decisions['situated']==decisions['model']);dc['constant_took_model_in_disagreement']+=int(decisions['model']!=decisions['empirical'] and decisions['constant']==decisions['model'])
    dc['situated_decisive_correct']+=int(me!=0 and vals['situated']==max(vals['model'],vals['empirical']))
    dc['constant_decisive_correct']+=int(me!=0 and vals['constant']==max(vals['model'],vals['empirical']))
    for one,two in [('situated','empirical'),('situated','constant'),('situated','model'),('situated','old_repeat'),('empirical','old_repeat'),('model','old_repeat')]:
     x=vals[one]-vals[two];v=pairs[one+'-'+two];v.update(n=1,gain=x,goal_delta=dg[one]-dg[two],win=int(x>0),loss=int(x<0),tie=int(x==0),different=int(decisions[one]!=decisions[two]))
 assert nc==Counter(meta['counts']) and ct==Counter(meta['native'])
 return dict(i=i,roles=sums,pairs=pairs,choices=dc,native=ct,counts=nc)
def main():
 out=P/sys.argv[1];end=j(out/'exit.json');assert end['complete'];ids=j(out/'start.json')['sources']
 with ProcessPoolExecutor(min(8,len(ids))) as ex:R=list(ex.map(check,[(out,i,w) for i,w in zip(ids,end['workers'])]))
 sums=defaultdict(Counter);pairs=defaultdict(Counter);c=Counter();d=Counter();native=Counter();train=Counter()
 for rr,w in zip(R,end['workers']):
  for g,v in rr['roles'].items():sums[g].update(v)
  for g,v in rr['pairs'].items():pairs[g].update(v)
  for t in w['training'].values():train.update(t)
  c.update(rr['counts']);d.update(rr['choices']);native.update(rr['native'])
 write(out/'audited.json',dict(counts=c,training=train,decisions=d,roles=sums,pairs=pairs,sources=R,native=native,wall=end['wall']));print(json.dumps(dict(counts=c,training=train,choices=d,roles=sums)))
if __name__=='__main__':main()

