from collect_reuse404_r2 import *
from recipient404 import measured
def work(arg):
 i,c,out,bank,model,mem,decision,wire=arg;W,lib,ip,early,late=sameC((c,out),i,None);ag={k:Agent.load(PRE/'feedback_v403'/str(i)/k) for k in 'UT'};sn=pk(PRE/'run1'/str(i)/'min10.pkl');use=Counter();up=Counter()
 for w in range(1 if wire else 4):
  Z,_,d,v0,u0=W.panel('blind',w,84);uu=Counter(u0);uu.update(v0);up.update(uu);ct=Counter()
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,c,k,z,b,'blind',w,early[k],late[k],f);rng=np.random.default_rng(c['seed']+i*41761+w*76183+(k=='T'));R=[]
    for h in rng.permutation(np.flatnonzero(z['reach']))[:(8 if wire else 14)]:
     h=int(h);a=E.start(h);x=z['x'][h];ep,_,_,_=origin(E,h,ag[k],sn[k]['default'][0]);m=ep.menu;me=codes(m);es=bank[k].propose(x,a['g'],me,a['legal'],4);p=model.public_choose(x,a['g'],me,es,0);aa=p['rich'];bb=p['base'];z0=es[aa-7] if aa>=7 else None;pa=z0['p'] if z0 else bb;rule=mem[i,k][z0['donor']] if z0 else None;E.stage='commit_initial';E.log('prospective',h,a['rt'],a['g'],me,bb,aa,pa,z0,rule)
     def full(t):
      B=E.play(h,t,m[bb]);P0=E.play(h,t,m[pa]);e=xrun(E,h,t,ep,pa,z0['t'],z0['a'],z0['b']) if z0 else B;rf=E.ref(h,t);rr=[B,P0,e];return rr,rf,dict(t=t,ids=[v['sid'] for v in rr],ref=rf['sid'])
     if z0:
      E.stage='paid_recipient_practice';rr,rf,pilot=full(0);v=measured(rr,rf['bit'],a['g'],z0,rule);pick,means=decision.decide(x,z0,me[pa]==me[bb],v)
     else:v=pilot=None;means={};pick={n:0 for n in ('past','terminal','current','follow','raw','base','parent')}
     E.stage='retain_whole';E.log('locked',h,pilot,v,pick,means);E.stage='independent_future';outcomes=[full(t)[2] for t in (-1,1,2,3)];R.append(dict(h=h,root=a['rt'],g=a['g'],m=me,b=bb,aa=aa,pa=pa,edit=z0,rule=rule,pilot=pilot,v=v,picks=pick,means=means,eval=outcomes))
    put(d/(k+'_cases.json'),R);ct.update(E.ct)
  use.update(ct);put(d/'usage.json',dict(native=ct,up=uu))
 return dict(use=use,up=up)
def main():
 out,pr,ft,ff=[P/x for x in sys.argv[1:5]];out.mkdir();wire='--wire' in sys.argv;S=[3] if wire else list(range(8));sp=j(pr/'start.json');c=sp['cfg'];c['starts']['blind']=21501000000 if wire else 21301000000;c['seed']=404991;put(out/'start.json',dict(cfg=c,sources=S,sha={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ('recipient_probe_protocol.md','recipient404.py','run_recipient404.py')},head=hashlib.sha256((ff/'decision.pkl').read_bytes()).hexdigest()));bank=pk(pr/'banks.pkl');model=pk(ft/'model.pkl');mem=pk(ff/'hypotheses.pkl');selector=pk(ff/'decision.pkl');t=time.monotonic()
 with ProcessPoolExecutor(min(4,len(S))) as ex:results=list(ex.map(work,[(i,c,out,bank[i],model,{(i,k):mem[i,k] for k in 'UT'},selector,wire) for i in S]))
 put(out/'exit.json',dict(complete=True,time=time.monotonic()-t,usage=results));print(results)
if __name__=='__main__':main()
