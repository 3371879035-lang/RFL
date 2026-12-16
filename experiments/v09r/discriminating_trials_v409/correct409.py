from env409 import *
from inquiry409 import Bank,features
from history409 import symbol
from portable408 import Policy
from stable409 import StableInquiry
def task(E,L,z,h,prev,bank,rng):
 sv=E.start(h);g=sv['g'];c=L.task(z['x'][h],sv['b'],g,sv['legal']);ep,bn=c.base.ep,c.st.b;E.stage='ordinary';E.log('issue_B',h,bn,codes(ep.menu));base=E.play(h,-1,ep.menu[bn]);rf=E.ref(h,-1)
 r=dict(h=h,rt=sv['rt'],g=g,bn=bn,first=[base['sid'],rf['sid']],failed=not bool(base['bit']&g))
 if not r['failed']:return r
 tr=base['tr'];four=prev.slate(tr,base['sub'],g,sv['legal'],rng);remaining=[x for x in options(base,sv['legal']) if x not in four]
 if len(four)!=4 or len(remaining)<2:return r
 six=four+[remaining[int(a)] for a in rng.choice(len(remaining),2,replace=False)];opts=six+[x for x in remaining if x not in six];r['opts']=six;r['all']=opts;r['legal']=sv['legal'];E.stage='offer';E.log('slate',h,six)
 sc=StableInquiry(bank,tr,g,opts);coin=int(rng.integers(len(opts)));qs=sc.ask(coin)
 E.stage='propose';E.log('open_question',h,opts,qs,sc.val,sc.info,sc.gain);r.update(q=qs,val=sc.val,info=sc.info,stable=sc.gain,coin=coin,direct=sc.s.direct)
 def run(t,ids):
  b=E.play(h,t,ep.menu[bn]);ref=E.ref(h,t);Y={};ii={}
  for q in sorted(set(map(int,ids))):
   e=xrun(E,h,t,ep,bn,*opts[q]);ii[q]=e['sid'];Y[q]=effect(b,e,ref,g,opts[q])
  return dict(y=Y,ids=[b['sid'],ref['sid'],ii],base=[int(bool(b['bit']&g)),float(u(facts(ref['bit'],b['bit'],g)))])
 E.stage='diagnose';zero=run(0,qs.values());nom={role:sc.read(role,q,zero['y'][q]) for role,q in qs.items()};E.stage='nominate';E.log('same_two',h,nom);E.stage='confirm_1';one=run(1,nom.values());E.stage='confirm_2';two=run(2,nom.values());keep={k:a if one['y'][a][1]+two['y'][a][1]+(zero['y'][a][1] if k=='direct3' else 0)>0 else -1 for k,a in nom.items()};E.stage='lock';E.log('open_lock',h,keep)
 E.stage='held';f=[run(t,list(range(6))+list(qs.values())) for t in range(3,11)];r.update(zero=zero,nom=nom,one=one,two=two,keep=keep,future=f);return r
def worker(args):
 i,src,out,wire=args;cfg=j(S4/'run1'/'start.json')['cfg'];cfg['starts']['blind']=114140900000 if wire else 111140900000;cfg['seed']=4092705 if wire else 4092957
 W,lib,ip,early,late=sameC((cfg,out/'capture'),i,None);L={k:Learner(V5/'feedback_v405',i,k) for k in 'UT'};prev={k:oldmodel(i,k) for k in 'UT'};banks={k:Bank.load(src/'models'/str(i)/(k+'.npz')) for k in 'UT'}
 counts=Counter();native=Counter();screen=Counter();start=time.monotonic()
 for w in range(1 if wire else 6):
  Z,_,d,up,ux=W.panel('blind',w,84);screen.update(up);screen.update(ux);cc=Counter()
  with gzip.open(d/'native.jsonl.gz','xt',encoding='utf8',compresslevel=1) as fh:
   for k in 'UT':
    z=Z[k];b,_=V.public_rule(z,lib[k],ip[k]);E=Board(W,cfg,k,z,b,'blind',w,early[k],late[k],fh)
    rng=np.random.default_rng(cfg['seed']+i*32452843+w*69557+(k=='T')*92399);items=[]
    for hh in rng.permutation(np.flatnonzero(z['reach']))[:5 if wire else 15]:
     r=task(E,L[k],z,int(hh),prev[k],banks[k],rng);items.append(r);counts.update(ordinary=1,failed=int(r['failed']),eligible=int('q' in r))
    put(d/(k+'_cases.json'),items);cc.update(E.ct)
  put(d/'usage.json',dict(native=cc,up=up,aux=ux));native.update(cc)
 return dict(i=i,counts=counts,native=native,screen=screen,seconds=time.monotonic()-start)
def main():
 mode,source,name=sys.argv[1:4];assert mode in ('wire','formal');wire=mode=='wire';src=P/source;assert j(src/'exit.json')['complete'];out=openout(name);ids=j(src/'start.json')['sources'];st=time.monotonic();put(out/'start.json',dict(mode=mode,A=source,sources=ids,sha={p:sha(P/p) for p in ('correct409.py','stable409.py','open_policy409.py','CORRECTION.md','ROTATION.md','history409.py','inquiry409.py','env409.py')}))
 with ProcessPoolExecutor(min(4,len(ids))) as ex:rr=list(ex.map(worker,[(i,src,out,wire) for i in ids]))
 put(out/'exit.json',dict(complete=True,workers=rr,wall=time.monotonic()-st));print([(r['i'],r['counts']) for r in rr])
if __name__=='__main__':main()

