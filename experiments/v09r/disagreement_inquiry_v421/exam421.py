from source421 import *
from exam420 import loader
from actor421 import prep,decide
def weights(wire):
 folder=P/('wire_fit' if wire else 'fit1');e=read(folder/'exit.json');assert e['complete'];out=[]
 for r in e['runs']:
  fn=folder/r['best']['file'];assert sha(fn)==r['best']['sha'];out.append(dict(np.load(fn)))
 return out
def book(M,C,R,ww,cs,gr,i,k,w):
 keys=gr['0']+gr['1']
 if not keys:return {}
 ctxs=[cs[u] for u in keys];take=lambda n:np.asarray([d[n] for d in ctxs]);r,px,st,inc,s,o=map(take,('root','px','stats','inc','s','o'));j,ctx,b=question(M,C,r,px,st,inc,s,o);d=prep(ctx,r,px,st,inc,s,o,R)
 # Random complete practice is chosen before seeing any new receipt; equal # trials, different actual lengths measured.
 coin=np.concatenate([np.random.default_rng(4215331+i*199993+(k=='T')*19477+w*837047+h*1777).integers(0,2,len(gr[str(h)])) for h in (0,1)]).astype(int)
 a=decide(d,ww,j,coin);assert a['eq'].max()<1e-7 and a['read'].min()>-1e-7
 pp={}
 for l,u in enumerate(keys):
  v=ctxs[l]['v'];stop=int(v['old'][0]);tabold=np.asarray(a['raw'][l]);ok=np.array([bool(inc[l]),False]);ok[s[l]]=True
  # V420 audit subgroup = V418 did not depart from its original stop under either question / any answer.
  nqh=int(a['q'][l]);oldq=int(j[l]);propose={n:[int(q[l]),t[l].tolist()] for n,(q,t) in a['arms'].items()}
  # Also register responsiveness for both questions with the old V420 reader and with the new one, including the unasked question.
  from actor420 import choose
  posttab=a['post'][l];leg=ok[None,:]|np.eye(2,dtype=bool)
  u0=choose(tabold,leg[:,None,:]);u1=choose(posttab,leg[:,None,:])
  basis=dict(inc=int(inc[l]),first=int(s[l]),firstobs=int(o[l]),oldstop=stop,old_null=bool((v['route'][0]==stop).all()),v420_both_inert=bool((u0==stop).all()),v421_both_inert=bool((u1==stop).all()),rights=ok.astype(int).tolist(),oldq=oldq,newq=nqh,arms=propose)
  for n in ('p','post','pre','g','gpost','h5','l','lpre','hpre','H','L','val','access','read','js','eq'):basis[n]=np.asarray(a[n][l]).tolist()
  pp[u]=basis
 return pp
def lock(card,observations):return {arm:t[observations[q]] for arm,(q,t) in card['arms'].items()}
def worker(arg):
 i,out,wire=arg;st=world(i,out,wire);N=base_net();M=oldactor(False);C=learned(False);R=loader(False);ww=weights(wire);start=time.monotonic();ct=Counter();ph=Counter()
 for w in range(1 if wire else 16):
  pan=panels19(st,w,'blind')
  for k in 'UT':
   fo=out/'capture'/str(i)/f'window_{w}_{k}';fo.mkdir()
   with gzip.open(fo/'chronology.jsonl.gz','xt',encoding='utf8',compresslevel=1) as f:
    rows,cs,boards,n,gr=common19(st,pan,k,i,w,wire,'blind',f,N,M);ct.update(n);p=book(M,C,R,ww,cs,gr,i,k,w);obs_marker(f,'book421',p);dec={}
    for u,card in p.items():
     c=cs[u];ta=c['tar'];j=c['job'];j.E.stage='test421';r=rows[u];r['O421']=[];dec[u]=[]
     for t in range(4,8):
      z=actual(j,t,ta);raw=[token(z,g) for g in ta];aa=lock(card,raw);dec[u].append(aa);r['O421'].append(z);obs_marker(f,'answer421',u,t,raw,aa)
    obs_marker(f,'seal421',dec)
    for u in p:
     c=cs[u];j=c['job'];j.E.stage='held421';rows[u]['Y421']=[compact(actual(j,t,c['tar'])) for t in range(24,56)]
    obs_marker(f,'end421',len(p));dump(fo/'records.json',dict(rows=rows,funded=gr,proposals=p,dec=dec));ct.update(test_wholes=8*len(p),held_wholes=64*len(p));[ph.update(e.ct) for e in boards]
 return dict(i=i,counts=ct,physical=ph,wall=time.monotonic()-start)
if __name__=='__main__':
 wire=sys.argv[1]=='wire';out=P/('wire_exam' if wire else 'exam1');fit=P/('wire_fit' if wire else 'fit1');ids=[0] if wire else list(range(8));begin(out);start=time.monotonic()
 if not wire:assert read(P/'wire_exam'/'audit.json')['complete']
 files=('PROTOCOL.md','MODEL.md','actor421.py','source421.py','exam421.py','audit421.py','fit421.py');dump(out/'start.json',dict(versions={n:sha(P/n) for n in files},fit=sha(fit/'exit.json'),wire=wire,ids=ids))
 with ProcessPoolExecutor(len(ids)) as ex:rs=list(ex.map(worker,[(i,out,wire) for i in ids]))
 dump(out/'exit.json',dict(complete=True,wall=time.monotonic()-start,workers=rs));print([(a['i'],a['counts']) for a in rs])
