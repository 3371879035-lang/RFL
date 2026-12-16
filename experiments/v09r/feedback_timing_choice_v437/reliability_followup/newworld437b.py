from common437b import *
SEED=43740181;START={'practice':1180143700000,'blind':1187143700000};WINDOW={'blind':3}
def setup(i,phase,out):
 c=rd(e.old.ev.S4/'run1'/'start.json')['cfg'];c['seed']=SEED;c['starts'].update(START)
 S,lib,ip,early,late=e.old.ev.sameC((c,out/'world'),i,None)
 return S,c,lib,ip,early,late,{k:e.old.ev.Learner(e.old.ev.V5/'feedback_v405',i,k) for k in 'UT'},{k:e.old.ev.oldmodel(i,k) for k in 'UT'}
def cases(i,phase,o,counts):
 S,c,lib,ip,el,lt,ag,prev=setup(i,phase,o)
 for w in range(WINDOW[phase]):
  panel=S.panel(phase,w,84)[0]
  for k in 'UT':
   z=panel[k];ref=e.old.ev.V.public_rule(z,lib[k],ip[k])[0];B=e.Quiet(S,c,k,z,ref,phase,w,el[k],lt[k],e.Null());rng=np.random.default_rng(SEED+i*96293+w*491+int(k=='T')*1223+int(phase=='blind')*2473)
   for ix in rng.permutation(np.flatnonzero(z['reach']))[:24]:
    h=int(ix);rr,p=e.old.ordinary(B,ag[k],z,h,prev[k],rng);counts['arrivals']+=1;counts['failed']+=rr['failed']
    if p is None:continue
    bo,ep=p;a,*other=[tuple(map(int,v)) for v in rr['opts']];b=next((v for v in other if v[0]!=a[0]),None)
    if b is None:continue
    rules=sorted([a,b]);j=e.Case(B,rr,ep,rules);ties=[];ys=[]
    for t in (0,1):
     rf,cr=j.obs(t,(0,3));ties.append([cr[0]['bit'],cr[3]['bit'],rf['bit']]);ys.append(int(V[j.confirm(t,3)]))
    tied=ys==[0,0];counts['two_legal']+=1;counts['double_tie']+=tied
    if tied or phase!='blind':
     counts['enrolled']+=1;yield dict(i=i,k=k,w=w,h=h,root=rr['rt'],g=rr['g'],r=rules,ties=ties,x=e.packx(bo,rules,rr['g'],ties).tolist(),original=e.reduced(bo)),j
    B.cache.clear();B.re.clear();B.ro.clear()
   counts.update({'native_'+a:n for a,n in B.ct.items()})
