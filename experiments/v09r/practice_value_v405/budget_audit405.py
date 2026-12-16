from audit405 import *
def one(fold):
 i=int(fold.parent.name);w=int(fold.name.split('_')[0]);D={k:[] for k in 'UT'};count=Counter();rows=[];modes=['active','follow','same_root_ordinary','other_root_ordinary','two_fresh','first','base','learned_routing'];runs=Counter()
 for z in map(json.loads,gzip.open(fold/'native.jsonl.gz','rt',encoding='utf8')):D[z[0]].append(z)
 for k,ds in D.items():
  Q={};Rf={};CX={};issued={};locked={};T1={};times={};common={}
  for t,z in enumerate(ds):
   key=z[3];tag=z[2]
   if tag=='episode':Q[key]=(z[4],z[5],z[6],None,z[8],z[9],z[10],None);count.update(episodes=1,steps=len(z[9]));times[key]=t
   elif tag=='edit':Q[key]=(z[4],z[5],z[6],z[7:10],z[11],z[12],z[13],z[10]);count.update(episodes=1,steps=len(z[12]),conditional_edits=1);times[key]=t
   elif tag=='ref':Rf[key]=(z[4],z[5],z[6][7],len(z[6][8]));count.update(episodes=1,steps=len(z[6][8]),refs=1);times[key]=t
   elif tag=='common_issue':common[key]=(t,z)
   elif tag=='context':CX[key]=z[4:]
   elif tag=='issue_all':issued[key]=(t,z)
   elif tag=='locked_budget':locked[key]=(t,z)
  assigned=set()
  for a in j(fold/(k+'_cases.json')):
   h,g=a['h'],a['g'];es=a['extras'];assert len({h,*es})==3 and not assigned.intersection([h,*es]);assigned.update([h,*es]);sid,rf=a['ordinary'];v=Q[sid];r=Rf[rf];assert CX[h][:2]==[a['root'],g] and v[:2]==r[:2]==(h,-1);Y=J(r[2],v[4],g);assert a['eligible']==bool(a['z'] and not Y[2]);runs['ordinary']+=1;runs['eligible']+=int(a['eligible']);assert common[h][0]<min(times[sid],times[rf])
   if not a['eligible']:assert h not in issued;continue
   def triple(who,t,quad,menu,b,p,z):
    rf,*ii=quad;rs=[Q[v] for v in ii];rr=Rf[rf];assert rr[:2]==(who,t) and all(v[:2]==(who,t) for v in rs);assert [z0[2] for z0 in rs]==[menu[b],menu[p],menu[p]]
    if z:
     assert rs[2][3]==[z['t'],z['a'],z['b']];tick=z['t'];ss=rs[1][6];trig=len(ss)>tick and ss[tick]==z['a'];assert trig==rs[2][7]
     if trig:assert rs[2][6][:tick]==ss[:tick] and rs[2][6][tick]==z['b']
     else:assert rs[2][5:7]==rs[1][5:7]
    return rs,rr,[J(rr[2],q[4],CX[who][1]) for q in rs]
   issue,iz=issued[h];lock,lz=locked[h];nb=a['near'];assert issue<lock and iz[4]==nb and nb==es[int(np.argmin(a['dist']))] and lz[4]==a['picks']
   A,ar,ay=triple(h,0,a['current'],a['m'],a['b'],a['p'],a['z']);N,nr,ny=triple(nb,-1,a['neighbor'],a['nm'],a['nb'],a['np'],a['nz']);costs={};distinct={};peer_alpha=float(a['dist'][es.index(nb)])
   for name,ss,rr,quad in [('current',A,ar,a['current']),('neighbor',N,nr,a['neighbor'])]:
    assert all(issue<times[q]<lock for q in quad);costs[name]=[3,1,sum(len(v[5]) for v in ss),rr[3]];distinct[name]=len(set(str((q[5],q[6])) for q in ss))
   tc=[2,2,0,0];assert [v[0] for v in a['two']]==es
   for xx,ss,sr,rr in a['two']:
    v,r=Q[sr],Rf[rr];assert v[:2]==r[:2]==(xx,-1) and max(times[sr],times[rr])<lock;tc[2]+=len(v[5]);tc[3]+=r[3]
   costs['two']=tc;assert a['picks']['follow']==max(range(3),key=lambda n:U(ay[n]));fs=[];traj=[]
   for t,quad in enumerate(a['held'],1):
    assert min(times[q] for q in quad)>lock;xx,_,y=triple(h,t,quad,a['m'],a['b'],a['p'],a['z']);fs.append([[U(z),z[2]] for z in y]);traj.append([[int(v[5]!=vv[5]) for v in xx] for vv in xx])
   outcomes=np.mean(fs,0);diff=np.mean(traj,0);pick=a['picks'];rows.append(dict(i=i,k=k,w=w,rt=a['root'],donor=a['z']['donor'],first=a['first'],goal=g,route=a['route'],picks=pick,costs=costs,distinct=distinct,distance=peer_alpha,averages=outcomes,physical=diff,value={s:outcomes[jj,0] for s,jj in pick.items()},goal_rate={s:outcomes[jj,1] for s,jj in pick.items()}))
 assert count==Counter(j(fold/'usage.json')['native']);return rows,runs,count
def summary(R,anchor='other_root_ordinary'):
 if not R:return {'n':0}
 out={};nc={};methods=R[0]['picks']
 for s in methods:
  u0=[r['value'][s] for r in R];delta=[r['value'][s]-r['value'][anchor] for r in R];goal=[r['goal_rate'][s] for r in R];dG=[r['goal_rate'][s]-r['goal_rate'][anchor] for r in R];out[s]=dict(utility=np.mean(u0),achieved=np.mean(goal),delta_vs_neighbor=np.mean(delta),delta_vs_neighbor_wlt=tri(delta),delta_goal_vs_neighbor=np.mean(dG),vs_same_read_current=np.mean([r['value'][s]-r['value']['same_root_ordinary'] for r in R]),vs_follow=np.mean([r['value'][s]-r['value']['follow'] for r in R]),choices_differ=sum(r['picks'][s]!=r['picks'][anchor] for r in R),physical_diff_fraction=np.mean([r['physical'][r['picks'][s],r['picks'][anchor]] for r in R]))
 for label in ('current','neighbor','two'):nc[label]=np.sum([r['costs'][label] for r in R],axis=0).tolist()
 return dict(n=len(R),roles=out,practice_cost_action_ref_steps=nc,mean_distinct_trajectories={v:np.mean([r['distinct'][v] for r in R]) for v in ('current','neighbor')})
def main():
 run,out=[P/s for s in sys.argv[1:3]];out.mkdir();ex=j(run/'exit.json');assert ex['complete'];C=Counter();D=Counter();R=[];K=set();expected=Counter()
 with ProcessPoolExecutor(5) as pool:
  for rs,d,c in pool.map(one,sorted(p.parent for p in run.glob('[0-7]/*/usage.json'))):C.update(c);D.update(d);R+=rs
 for v in ex['usage']:expected.update(v['native'])
 assert C==expected and len({(r['i'],r['k'],r['rt']) for r in R})==len(R)
 result=dict(counts=D,all=summary(R),sources={str(i):summary([r for r in R if r['i']==i]) for i in sorted({r['i'] for r in R})},native=C);(out/'result.json').write_text(enc(result),encoding='utf8')
 with gzip.open(out/'roots.jsonl.gz','xt',encoding='utf8') as f:
  for r in R:f.write(enc(r)+'\n')
 print(D,C)
if __name__=='__main__':main()

