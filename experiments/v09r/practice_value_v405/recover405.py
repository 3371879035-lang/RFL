"""Reconstruct from the actually paid, already completed practice episodes; NO simulator call."""
from online405 import Line,ROLES,acts,Counter,pk,save,put,j,np,P5,S4,copy
from bridge405 import Static,codes,witness,router_x,facts,u
from replay405 import raw
from concurrent.futures import ProcessPoolExecutor
import sys,time,hashlib
from adapter403 import Model as Generator
def close(a,b):return np.allclose(a,b,rtol=1e-12,atol=2e-12)
def memories(a,b):
 assert a.n==b.n and list(a.D)==list(b.D)
 for k,z in a.D.items():
  zz=b.D[k];assert len(z)==len(zz)
  for (v,w),(vv,ww) in zip(z,zz):assert np.array_equal(v,vv) and np.array_equal(w,ww)
def check(snap,lines):
 errors=[]
 for k,G in lines.items():
  for s,L in G.items():
   W,km,n,mem,tag=snap[k][s];assert L.tag==tag
   memories(km,L.keepmem);memories(mem,L.memory)
   for a,b in [(W,L.live)]+[(getattr(getattr(n,key),v),getattr(getattr(L.net,key),v)) for key in ('pre','rich','scalar','r0','r1','adv') for v in ('A','B','W')]:
    errors.append(float(np.max(np.abs(a-b))));assert close(a,b)
   for key in ('pre','rich','scalar','r0','r1','adv'):assert getattr(n,key).n==getattr(L.net,key).n
 return max(errors)
def work(args):
 orig,out,i,wire=args;d=orig/str(i);S=S4/'feedback_v404_complete';N=pk(P5/'warm1'/'initial.pkl');ll={k:{s:Line(N) for s in ROLES} for k in 'UT'};gen={k:Generator(S,i,k,'component_core') for k in 'UT'};reader=pk(S/'public_model.pkl');bank={k:pk(S/str(i)/k/'experience.pkl') for k in 'UT'};rules=pk(S/'donor_questions.pkl');seen=0;comp=0;crit=0;C=Counter();up=Counter();mid='last' if wire else 'min10';mi=j(d/(mid+'.json'))['waves'];bw=1 if wire else 4;w=0;clock=time.monotonic();err=None
 while (d/(f'{w:03}_practice')/'usage.json').exists():
  f=d/(f'{w:03}_practice');data=raw(f);usage=j(f/'usage.json');C.update(usage['native']);up.update(usage['screen'])
  with np.load(f/'public_before.npz') as F:
   for k in 'UT':
    xx=F[k+'_x'];rr,rf,ctx=data[k];ls=ll[k];cc={};ca=j(f/(k+'_cases.json'))
    def st(h):
     if h not in cc:
      a=ctx[h];x=xx[h];m=codes(gen[k].begin(x,a[6],a[5],a[8]).ep.menu);es=bank[k].propose(x,a[5],m,a[8],4);cc[h]=Static(x,a[5],m,es,reader)
     return cc[h]
    if w%bw==0:
     for L in ls.values():L.stage(w)
    for h,g,sel,vals in ca['reviews']:
     c=st(h);assert c.g==g
     for s,L in ls.items():
      old,new=sel[s];assert (old,new)==L.comp(c);v0,v1,ref,delta=vals[s];dd=u(facts(rf[ref],rr[v1]['bit'],g))-u(facts(rf[ref],rr[v0]['bit'],g));assert delta==dd;L.balance+=delta;L.diffs+=int(new!=old);L.reviews+=1
     comp+=1
    for z in ca['records']:
     c=st(z['h']);assert [c.b,c.p]==[z['B'],z['P']] and (c.z is None or c.z['donor']==z['edit']['donor'])
     for s in ROLES:
      L=ls[s];q=z['groups'][s];PV,km=L.before(c);m=L.memory.read(c);first=acts(PV,c);assert first==q['first'] and close(PV,q['prev']) and close(m,q['read']) and L.tag==q['live'];y0=facts(rf[q['ref']],rr[q['sid']]['bit'],c.g);assert np.array_equal(y0,q['y0']);rx=router_x(c,m,first,y0);assert abs(L.net.route(rx)-q['adv'])<1e-9;train=[(c,km,first,y0)]
      if q['paired']:
       ids=q['extra'];tr=[rr[sid] for sid in ids[:3]];rule=rules[i,k][c.z['donor']];ob=witness(c,tr,rf[ids[3]],rule);assert np.array_equal(ob[0],q['obs'][0]) and close(ob[1][:,-7:],q['obs'][1]);train.extend((c,km,ix,ob[0][ix]) for ix in c.unique)
      else:
       for hh,ix,sid,ref in q['extra']:
        sc=st(hh);m0=L.keepmem.read(sc);train.append((sc,m0,ix,facts(rf[ref],rr[sid]['bit'],sc.g)))
      pick=q['pick'];sid,ref=q['revisit'];y1=facts(rf[ref],rr[sid]['bit'],c.g);assert np.array_equal(y1,q['y1'])
      for a,b,ix,yy in train:L.net.preadd(a,b,ix,yy)
      L.net.preadd(c,km,pick,y1)
      if q['paired']:
       L.net.postadd(c,m,ob,pick,y1);dy=u(ob[0]);lm=ob[1][1];L.memory.add(c,[dy[1]-dy[0],dy[2]-dy[1],ob[2] if s=='feedback' else 0.,lm[-3] if s=='feedback' else 0.])
      if q['offer'] and s in ('feedback','terminal'):L.net.routeadd(rx,q['paired'],q['prob'],float(u(y1)-u(y0)))
     seen+=1
    for s,L in ls.items():
     L.net.seal()
     if (w+1)%bw==0:assert L.verdict()==ca['admissions'][s];crit+=1
  w+=1
  if w==mi:err=check(pk(d/(mid+'.pkl')),ll)
 assert w>=mi and err is not None
 if not wire:assert w==j(P5/'pause_20261203_local.json')['completed_waves'][i]
 save(out/f'{i}.pkl',ll);res=dict(source=i,waves=w,root_tasks=seen,default_review_roots=comp,checked_admissions=crit,checkpoint=mid,checkpoint_waves=mi,max_checkpoint_array_abs_diff=err,counts=C,screen=up,reconstruction_seconds=time.monotonic()-clock,simulator_rollouts=0);put(out/f'{i}.json',res);return res
def main():
 orig,out=[P5/x for x in sys.argv[1:3]];out.mkdir();cfg=j(orig/'start.json');S=cfg['sources'];wire='--wire' in sys.argv
 for f,sha in cfg['code'].items():assert hashlib.sha256((P5/f).read_bytes()).hexdigest()==sha
 with ProcessPoolExecutor(len(S)) as ex:results=list(ex.map(work,[(orig,out,i,wire) for i in S]))
 put(out/'exit.json',dict(complete=True,workers=results));print([(r['source'],r['waves'],r['max_checkpoint_array_abs_diff']) for r in results])
if __name__=='__main__':main()

