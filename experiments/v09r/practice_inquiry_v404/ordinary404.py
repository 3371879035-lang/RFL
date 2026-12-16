from collect_reuse404_r2 import *
from public404 import PublicTransfer
def work(a0):
 i,c,out,bank,model,dec,wire=a0;W,lib,ip,early,late=sameC((c,out),i,None);ag={k:Agent.load(PRE/'feedback_v403'/str(i)/k) for k in 'UT'};sn=pk(PRE/'run1'/str(i)/'min10.pkl');use=Counter();up=Counter()
 for w in range(1 if wire else 5):
  Z,_,d,v0,u0=W.panel('blind',w,84);u0=Counter(u0);u0.update(v0);up.update(u0);ct=Counter()
  with gzip.open(d/'paths.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,c,k,z,b,'blind',w,early[k],late[k],f);rng=np.random.default_rng(404985+i*51437+w*61909+(k=='T'));R=[]
    for h in rng.permutation(np.flatnonzero(z['reach']))[:(8 if wire else 14)]:
     h=int(h);a=E.start(h);x=z['x'][h];ep,_,_,_=origin(E,h,ag[k],sn[k]['default'][0]);m=ep.menu;me=codes(m);es=bank[k].propose(x,a['g'],me,a['legal'],4);draw=int(rng.integers(len(es))) if es else 0;p=model.public_choose(x,a['g'],me,es,draw)
     for n in ('rich','struct'):p['admitted_'+n]=p[n if dec[f'{i}:{k}'][n]['admit'] else 'base']
     for n in ('rich','struct','admitted_rich','admitted_struct','nearest','uniform'):
      ii=p[n];p['parent_'+n]=es[ii-7]['p'] if ii>=7 else ii
     E.stage='public_decision';E.log('commit_ordinary_requests',h,a['rt'],a['g'],me,es,p,draw);E.stage='actual_ordinary_tasks';ans={}
     for ii in sorted(set(p.values())):
      if ii<7:q=E.play(h,-1,m[ii])
      else:
       e=es[ii-7];q=xrun(E,h,-1,ep,e['p'],e['t'],e['a'],e['b'])
      ans[ii]=q['sid']
     E.stage='external_scoring_only';rf=E.ref(h,-1);R.append(dict(h=h,root=a['rt'],g=a['g'],menu=me,es=es,p=p,draw=draw,ids=ans,rf=rf['sid']))
    put(d/(k+'_cases.json'),R);ct.update(E.ct)
  put(d/'usage.json',dict(native=ct,up=u0));use.update(ct)
 return dict(use=use,up=up)
def main():
 r=P/sys.argv[1];r.mkdir();pr=P/sys.argv[2];m=P/sys.argv[3];wire='--wire' in sys.argv;S=[3] if wire else list(range(8));sp=j(pr/'start.json');cfg=sp['cfg'];cfg['starts']['blind']=20701000000 if wire else 20501000000;cfg['seed']=404985;put(r/'start.json',dict(sources=S,cfg=cfg,weights=hashlib.sha256((m/'model.pkl').read_bytes()).hexdigest(),admission=hashlib.sha256((m/'admission.json').read_bytes()).hexdigest(),amendment=hashlib.sha256((P/'public_receipt_amendment.md').read_bytes()).hexdigest()));bank=pk(pr/'banks.pkl');model=pk(m/'model.pkl');dec=j(m/'admission.json');t=time.monotonic()
 with ProcessPoolExecutor(min(4,len(S))) as ex:results=list(ex.map(work,[(i,cfg,r,bank[i],model,dec,wire) for i in S]))
 put(r/'exit.json',dict(complete=True,usage=results,wall=time.monotonic()-t));print(results)
if __name__=='__main__':main()
