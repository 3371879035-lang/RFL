from paths import *
from audit410 import trip
from audit407 import nsteps
from collections import defaultdict
def parse(dp):
 raw={};mark={};cost=Counter()
 with gzip.open(dp/'native.jsonl.gz','rb') as f:
  for ix,l in enumerate(f):
   v=json.loads(l);k,st,t=v[:3]
   if t in ('episode','edit','ref'):
    key=(k,v[3]);assert key not in raw;raw[key]=(v,ix);cost.update(episodes=1,steps=nsteps(v),refs=int(t=='ref'),conditional_edits=int(t=='edit'))
   elif t in ('issue_B','slate','plans_b','nom_b','lock_b'):
    key=k,v[3],t;assert key not in mark;mark[key]=v,ix
 assert cost==Counter(read(dp/'usage.json')['native']);return raw,mark,cost
comparisons=[('mixed',b) for b in ('constant','self','cross','common','direct3','live','rotated')]+[('self','self_two'),('cross','cross_two'),('self','direct3'),('cross','self'),('common','self'),('rotated','self'),('live','self')]
def process(args):
 i,out,wire=args;md=models(i);router=Router(B/'router1'/'route.npz');metrics=defaultdict(Counter);pairs=defaultdict(Counter);cp=Counter();examples={};nats=Counter();counts=Counter();seen=set();wv=[]
 for dp in sorted((out/'capture'/str(i)).glob('*_blind')):
  raw,mk,co=parse(dp);nats.update(co);ws=Counter()
  for k in 'UT':
   for r in read(dp/(k+'_cases.json')):
    rt,h,g=r['rt'],r['h'],r['g'];lo=126141000000 if wire else 121141000000;assert lo<=rt<lo+100000000 and (k,rt) not in seen;seen.add((k,rt));b,bi=raw[k,r['first'][0]];re,ri=raw[k,r['first'][1]]
    assert mk[k,h,'issue_B'][1]<min(bi,ri) and b[4:6]==re[4:6]==[h,-1] and r['failed']==(not bool(b[8]&g));yes='q' in r;counts.update(ordinary=1,failed=int(r['failed']),eligible=int(yes))
    if not yes:assert (k,h,'plans_b') not in mk and (k,h,'slate') not in mk;continue
    o=r['opts'];offer,si=mk[k,h,'slate'];pp,pi=mk[k,h,'plans_b'];nm,ni=mk[k,h,'nom_b'];lk,li=mk[k,h,'lock_b'];assert max(bi,ri)<si<pi<ni<li and o==offer[4] and len(set(map(tuple,o)))==6
    dec=decided(md[k],b[9],g,o);plans=router.plans(dec,o);q=dec.q;qs={part:q if part!='direct3' else dec.qs['direct3'] for part in plans}
    assert qs==pp[4]==r['q'] and {n:t.tolist() for n,t in plans.items()}==pp[5]
    obs,c0=trip(raw,k,r,r['obs'],0,pi,ni,'real_probe');one,c1=trip(raw,k,r,r['one'],1,ni,li,'whole_one');two,c2=trip(raw,k,r,r['two'],2,ni,li,'whole_two')
    nom={n:int(tab[sym(obs[qs[n]])]) for n,tab in plans.items()};keep={n:a if one[a][1]+two[a][1]+(obs[a][1] if qs[n]==a and n not in ('cross_two','self_two') else 0)>0 else -1 for n,a in nom.items()}
    assert set(obs)==set(qs.values()) and set(one)==set(two)==set(nom.values()) and r['nom']==nm[4]==nom and r['keep']==lk[4]==keep
    A=[]
    for jj,t in enumerate(r['future'],3):
     yy,_=trip(raw,k,r,t,jj,li,10**15,'fresh_visits');assert set(yy)==set(range(6));A.append([yy[a] for a in range(6)])
    A=np.asarray(A);assert A.shape==(8,6,3);Y=A[:,:,1].mean(0);G=A[:,:,2].mean(0);v={n:float(Y[a]) if a>=0 else 0. for n,a in keep.items()};rot,nn,oc=calcrot(dec,plans,A);rotu={n:z.mean() for n,z in rot.items()};gb=np.mean([t['base'][0] for t in r['future']])
    for n,a in nom.items():
     sel=keep[n];z=metrics[n];z.update(n=1,u=v[n],r=rotu[n],nom_good=int(Y[a]>0),help=int(v[n]>0),harm=int(v[n]<0),kept_tie=int(sel>=0 and v[n]==0),goal=gb+(G[sel] if sel>=0 else 0),steps=c0[qs[n]]+c1[a]+c2[a],used_q_once=int(qs[n]==a and n not in ('self_two','cross_two')))
    for l,side in comparisons:
     du=v[l]-v[side];dr=rotu[l]-rotu[side];z=pairs[l+'-'+side];z.update(n=1,d=du,r=dr,win=int(du>0),loss=int(du<0),tie=int(du==0),rw=int(dr>1e-12),rl=int(dr< -1e-12),action=int(nom[l]!=nom[side]),different_final=int(keep[l]!=keep[side]))
     if l=='mixed':ws.update({side:du,'r_'+side:dr})
    ws['n']+=1;diff=nom['cross']!=nom['self'];gap=v['cross']-v['self'];sel=nom['mixed']==nom['cross'];rf=rot['cross']-rot['self'];rd=nn['cross']!=nn['self'];rs=nn['mixed']==nn['cross']
    cp.update(n=1,disagree=int(diff),selected_cross=int(diff and sel),cross_adv=int(gap>0),self_adv=int(gap<0),correct=int(gap!=0 and (sel==(gap>0))),wrong=int(gap!=0 and (sel!=(gap>0))),best_possible=max(v['cross'],v['self']),rot_first=8,rot_disagree=int(rd.sum()),rot_selected_cross=int((rs&rd).sum()),rot_cross_adv=int((rf>1e-12).sum()),rot_self_adv=int((rf< -1e-12).sum()),rot_correct=int(((abs(rf)>1e-12)&(rs==(rf>0))).sum()),rot_best=float(np.maximum(rot['cross'],rot['self']).mean()),positive_offer=int(Y.max()>0))
    if gap:
     outcome='right' if sel==(gap>0) else 'wrong';key=('picked_transfer_' if sel else 'picked_self_')+outcome
     if key not in examples:
      vo=float(view(dec,o)[sym(obs[q])]@router.weights['mixed']);examples[key]=dict(source=i,k=k,rt=rt,query=o[q],actual=obs[q],predicted_gap=vo,picked='cross' if sel else 'self',cross=o[nom['cross']],self=o[nom['self']],cross_trials=[one[nom['cross']][1],two[nom['cross']][1]],self_trials=[one[nom['self']][1],two[nom['self']][1]],returns=[v['cross'],v['self']])
  wv.append(ws)
 man=next(t for t in read(out/'exit.json')['workers'] if t['i']==i);assert nats==Counter(man['cost']) and counts==Counter(man['n'])
 return dict(i=i,n=counts,cost=nats,metrics=metrics,comparisons=pairs,diagnosis=cp,examples=examples,paired_waves=wv)
def combine(rows):
 s=Counter()
 for d in rows:s.update(d)
 return s
def main():
 mode,name=sys.argv[1:3];out=B/name;ids=modes(mode);assert read(out/'exit.json')['complete'] and sha(B/'router1'/'route.npz')==read(out/'start.json')['router']
 with ProcessPoolExecutor(len(ids)) as pool:rows=list(pool.map(process,[(i,out,mode=='wire') for i in ids]))
 N=combine(z['n'] for z in rows);M={s:combine(z['metrics'][s] for z in rows) for s in rows[0]['metrics']};C={}
 for pair in rows[0]['comparisons']:
  vals=[e['comparisons'][pair] for e in rows];c=combine(vals);C[pair]=dict(c,source_signs=[[sum(s[tag]>1e-12 for s in vals),sum(s[tag]<-1e-12 for s in vals),sum(abs(s[tag])<=1e-12 for s in vals)] for tag in ('d','r')])
 report=dict(n=N,metrics=M,pairs=C,diagnosis=combine(z['diagnosis'] for z in rows),sources=rows,cost=combine(z['cost'] for z in rows),readout_sha=sha(Path(__file__)))
 dump(out/'result.json',report)
 print('counts',N,'diagnosis',report['diagnosis']);print([(s,round(m['u']/m['n'],6),round(m['r']/m['n'],6)) for s,m in M.items()])
if __name__=='__main__':main()

