import audit406 as A
from audit406 import P,j,J,tri,Counter,gzip,json,fmean
import sys,math
N=('same','next','uniform','archive','old')
def readtrain(d):
 C=Counter();goals=Counter();labels=[];roots=set()
 with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:lines=list(map(json.loads,f))
 for k in 'UT':
  rr={};ref={};ev={};ii={}
  for tm,z in enumerate(lines):
   if z[0]!=k:continue
   tag,s=z[2:4]
   if tag=='ref':ref[s]=(z[4],z[5],z[6][7]);C.update(episodes=1,refs=1,steps=len(z[6][8]))
   elif tag=='episode':rr[s]=(z[4],z[5],z[6],None,z[8],z[9],z[10]);C.update(episodes=1,steps=len(z[9]))
   elif tag=='edit':rr[s]=(z[4],z[5],z[6],z[7:10],z[11],z[12],z[13],z[10]);C.update(episodes=1,steps=len(z[12]),conditional_edits=1)
   elif tag=='issue_random':ev[s]=tm,z[4];continue
   else:continue
   ii[s]=tm
  for r in j(d/(k+'_cases.json')):
   h=r['h'];key=(int(d.parent.name),k,r['rt']);assert key not in roots;roots.add(key);g=r['g'];base,rf=r['first'];bs=rr[base];rs=ref[rf];assert bs[:2]==rs[:2]==(h,-1) and bs[2]==r['menu'][r['base']];fail=J(rs[2],bs[4],g)[1]==0;goals['ordinary']+=1;goals['failed']+=int(fail);assert fail==r['failed']
   if not fail:assert h not in ev;continue
   x=r['option'];t,a,b=x;when,xx=ev[h];assert xx==x and a==bs[6][t] and a!=b and (t!=4 or r['legal'][b]) and max(ii[base],ii[rf])<when
   yy=[]
   for tape,(bi,rf0,ei) in zip((-1,0),r['trials']):
    bp,ep,rfp=rr[bi],rr[ei],ref[rf0];assert bp[:2]==ep[:2]==rfp[:2]==(h,tape) and bp[2]==ep[2]==bs[2] and ep[3]==x and when<ii[ei]
    if tape==0:assert when<min(ii[bi],ii[rf0])
    else:assert (bi,rf0)==(base,rf)
    hit=len(bp[6])>t and bp[6][t]==a;assert hit==ep[7]
    if hit:assert ep[6][:t]==bp[6][:t] and ep[6][t]==b
    else:assert ep[5:7]==bp[5:7]
    yy.append(J(rfp[2],ep[4],g)[0]-J(rfp[2],bp[4],g)[0])
   assert yy==r['labels'];labels.append((k,*yy))
 assert C==Counter(j(d/'usage406.json')['native']);return C,goals,labels,roots
def stats(R):
 def d(r,s):return r['future'][s][0]-r['future']['B'][0]
 def g(r,s,ret=False):return r['future'][s if not ret or r['kept'][s] else 'B'][1]
 def m(z):return fmean(list(z))
 out={}
 for s in N:
  raw=[d(r,s) for r in R];sel=[d(r,s) if r['kept'][s] else 0 for r in R]
  q=dict(proposed_effect=m(raw),proposed_wlt=tri(raw),proposed_goal=m(g(r,s) for r in R),kept=sum(r['kept'][s] for r in R),retained_effect=m(sel),retained_wlt=tri(sel),retained_goal=m(g(r,s,1) for r in R),candidate_uncovered=sum(r['seen'][s]==0 for r in R),foregone_positive=sum(v>0 and not r['kept'][s] for v,r in zip(raw,R)),practice_cost=[sum(r['practice_cost'][s][ix] for r in R) for ix in range(4)])
  if s in ('same','next','old'):
   rd=[d(r,'uniform') for r in R];pp=[r['randpred'][s] for r in R];own=[r['pred'][s] for r in R]
   q.update(on_common_random_mse=m((p-a)**2 for p,a in zip(pp,rd)),on_own_selected_mse=m((p-a)**2 for p,a in zip(own,raw)),mean_pred_selected=m(own),mean_pred_uniform=m(pp),pred_selected_positive=sum(p>0 for p in own))
  out[s]=q
 a=out['same'];b=out['next'];vd=[d(r,'next')-d(r,'same') for r in R];hd=[(d(r,'next') if r['kept']['next'] else 0)-(d(r,'same') if r['kept']['same'] else 0) for r in R]
 return dict(n=len(R),base_goal=m(r['future']['B'][1] for r in R),on_random_zero_mse=m(d(r,'uniform')**2 for r in R),methods=out,next_minus_same=dict(proposed_effect=m(vd),proposed_wlt=tri(vd),retained_effect=m(hd),retained_wlt=tri(hd),choices_differ=sum(r['enc']['next']!=r['enc']['same'] for r in R)))
def main():
 run=P/sys.argv[1];out=P/sys.argv[2];out.mkdir();ex=j(run/'exit.json');assert ex['complete'];C=Counter();D=Counter();labels=[];R=[];A.N=N;roots=set();bl=set();B=Counter();fs=Counter()
 for f in sorted(run.glob('capture/*/*_practice/usage406.json')):
  d=f.parent;cnt,go,yy,rt=readtrain(d);assert not (rt&roots);roots.update(rt);D.update(go);C.update(cnt);labels.extend(yy);i=int(d.parent.name)
  for k,v,u0 in yy:fs[i,k]+=1
 for f in sorted(run.glob('capture/*/*_blind/usage406.json')):
  d=f.parent;rr,go,c=A.panel(d);B.update(go);C.update(c);z={}
  with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as g0:
   for line in g0:
    v=json.loads(line)
    if v[2]=='propose_all':z[v[0],v[3]]=v[5:7]
  K={}
  for k in 'UT':
   for r in j(d/(k+'_cases.json')):
    ky=int(d.parent.name),k,r['rt'];assert ky not in roots and ky not in bl;bl.add(ky)
    if r['failed']:
     p1,p2=z[k,r['h']];assert p1==r['predictions'] and p2==r['random_prediction'];K[k,r['rt']]=p1,p2
  for r in rr:r['pred'],r['randpred']=K[r['k'],r['rt']]
  R.extend(rr)
 EC=Counter()
 for r in ex['workers']:
  EC.update(r['native'])
  for k,v in r['examples'].items():assert fs[r['source'],k]==v
 assert EC==C and len(labels)==D['failed'] and len(R)==B['failed']
 Y=dict(n=len(labels),same_wlt=tri([v for _,v,w in labels]),next_wlt=tri([w for _,v,w in labels]),different=sum(v!=w for _,v,w in labels),different_sign_of_nonzero=sum(v*w<0 for _,v,w in labels))
 result=dict(training=D,blind=B,training_labels=Y,native=C,results=stats(R),sources={i:stats([r for r in R if r['i']==i]) for i in sorted({r['i'] for r in R})},wall=ex['wall'])
 (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf8')
 with gzip.open(out/'roots.jsonl.gz','xt',encoding='utf8') as f:
  for r in R:f.write(json.dumps(r)+'\n')
 print(D,B,C)
if __name__=='__main__':main()

