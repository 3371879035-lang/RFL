from pathlib import Path
import sys
H=Path(__file__).resolve().parent; P=H.parent/'feedback_timing_choice_v437'; S=P/'reliability_followup';sys.path.insert(0,str(S))
from common437b import *
from concurrent.futures import ProcessPoolExecutor
SEED=43906187;START={'practice':1275143900000,'blind':1316143900000};WINDOW={'practice':4,'blind':6}
def cases(i,phase,o,counts):
 c=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'].update(START)
 ss,lib,ip,el,lt=e.old.ev.sameC((c,o/'world'),i,None)
 ag={k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'};prev={k:e.old.ev.oldmodel(i,k) for k in 'UT'}
 for w in range(WINDOW[phase]):
  panel=ss.panel(phase,w,84)[0]
  for k in 'UT':
   z=panel[k];ref=e.old.ev.V.public_rule(z,lib[k],ip[k])[0];B=e.Quiet(ss,c,k,z,ref,phase,w,el[k],lt[k],e.Null());rng=np.random.default_rng(SEED+i*96293+w*491+int(k=='T')*1223+int(phase=='blind')*2473)
   for ix in rng.permutation(np.flatnonzero(z['reach']))[:24]:
    h=int(ix);rr,p=e.old.ordinary(B,ag[k],z,h,prev[k],rng);counts['arrivals']+=1;counts['failed']+=rr['failed']
    if p is None:continue
    bo,ep=p;a,*other=[tuple(map(int,v)) for v in rr['opts']];b=next((v for v in other if v[0]!=a[0]),None)
    if b is None:continue
    rules=sorted([a,b]);j=e.Case(B,rr,ep,rules);ties=[];ys=[]
    for t in (0,1):
     rf,cr=j.obs(t,(0,3));ties.append([cr[0]['bit'],cr[3]['bit'],rf['bit']]);ys.append(int(V[j.confirm(t,3)]))
    counts['two_legal']+=1;counts['double_tie']+=ys==[0,0]
    if ys==[0,0]:
     counts['enrolled']+=1;yield dict(i=i,k=k,w=w,h=h,root=rr['rt'],g=rr['g'],r=rules,ties=ties,x=e.packx(bo,rules,rr['g'],ties).tolist(),original=e.reduced(bo)),j
    B.cache.clear();B.re.clear();B.ro.clear()
   counts.update({'native_'+a:n for a,n in B.ct.items()})
def compact(q,raw,ed,c):
 m,w,wp,b,bc=panel_one(raw,q['r'],ed,c);lens={int(k):len(v['sub']) for k,v in raw['ctrl'].items()}
 base=[sum(min(lens[v],q['r'][d//2][0]+1) for v in pair_) for d,pair_ in enumerate(ED)]
 return [m,w,wp,b,bc,base]
def collect(i):
 o=H/'practice';f=o/f'run_{i}.jsonl.gz';ct=Counter()
 with gzip.open(f,'xt',encoding='utf8',compresslevel=1) as fp:
  def note(t,v):fp.write(enc([t,v])+'\n')
  for q,j in cases(i,'practice',o,ct):
   note('case',[q,[j.raw(0),j.raw(1)]])
   for t in range(40,88):
    ed,c=j.factorial(t);note('held',[j.raw(t),ed,c])
   note('end',q['root'])
 out=dict(i=i,n=ct['enrolled'],ct=ct,sha=dig(f));wr(o/f'exit_{i}.json',out);return out
def main():
 o=H/'practice';o.mkdir();(o/'world').mkdir();wr(o/'start.json',dict(utc=time.time(),seed=SEED,starts=START,windows=WINDOW,protocol=dig(H/'PROTOCOL.md'),collector=dig(Path(__file__))))
 with ProcessPoolExecutor(8) as pp:r=list(pp.map(collect,range(8)))
 wr(o/'done.json',dict(utc=time.time(),workers=r));print([a['n'] for a in r],flush=True)
if __name__=='__main__':main()

