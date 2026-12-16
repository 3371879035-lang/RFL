"""Consume signed public receipts and independent full trajectories. No simulator calls."""
from engine442 import *
from infer442 import RouteSelector
from audit441 import recon,receipt,next_tag
def near(x,y):np.testing.assert_allclose(x,y,atol=2.e-7,rtol=2.e-6)
def readjob(job):
 i,phase=job;train=phase=='practice';o=V/phase;path=o/f'raw_{i}.jsonl.gz';s=rd(o/f'exit_{i}.json');assert dig(path)==s['raw'];dst=o/f'data_{i}.npz';assert dig(dst)==s['sha'];lib=Library();cal=rd(PRE/'fit'/'lock.json');model=RouteSelector() if not train else None
 with np.load(dst) as f0:D=dict(f0)
 tally=Counter();qsh=[]
 with gzip.open(path,'rb') as fp:
  seq=iter(map(json.loads,fp));tag=lambda n:next_tag(n,seq)
  for n0,entry in enumerate(seq):
   if train and n0==2:break
   typ,s=entry;assert typ=='case' and D['rt'][n0]==s['root'] and not s['original']['bit']&s['g'];x=e.packx(s['original'],s['r'],s['g'],s['ties']);near(x,s['x']);task=lib.task(x);ba=task[3];fresh=Expert(task,cal['k']);old=fresh;c0=0
   for it in range(7):
    v=single(old).nominate(0,0,False) if it==6 else None;qq=fullq(0,v) if v is not None else SOURCE[it];assert tag('source_issue')==[2+it,qq];z,c,raw=tag('source_read');assert recon(s,qq,raw,2+it,lib,ba)==(z,c);c0+=c;old=old.updated(qq,z)
   inc=v if single(old).gain(0,v)>0 else 0;assert tag('carry')==[inc,c0] and D['inc'][n0]==inc and D['ch'][n0]==c0;tally['source_tickets']+=7
   qdose=[]
   for b in (0,1):
    assert tag('branch')==b;ds=[]
    for j,t in enumerate((12,22)):
     cache={}
     def buy(tm,qq):
      if (tm,qq) not in cache:
       assert tag('issue')==[tm,qq];z,c,raw=tag('read');assert recon(s,qq,raw,tm,lib,ba)==(z,c);tally['checked_target_tickets']+=1;cache[tm,qq]=z,c
      return cache[tm,qq]
     z,c=buy(t,COMMON);h=mode(old,fresh,cal['rho'],'active').read(COMMON,z);routes,legacy,X,fore,res=make_plan(h,s['x'],inc,c,z);pl=tag('plan');assert pl['t']==t and pl['queries']==routes and pl['legacy']==legacy and (pl['cz'],pl['cp'])==(z,c);near(pl['rho'],h.rho);near(pl['forecast'],fore);assert X.tobytes()==D['X'][n0,b,j].tobytes() and pl['xhash']==hashlib.sha256(X.tobytes()).hexdigest()
     for q in range(4):
      assert pl['signed_nom'][q]==res[q]['nom'];near(pl['p'][q],res[q]['m'])
     if train:assert pl['selection'] is None and pl['score'] is None
     else:
      pred,parts=model.predict(X);q0=lambda k:int(np.argmax(np.r_[0,pred[k]]))
      expect=[q0(k) if k in pred else {'ordinary':0,'legacy':legacy,'whole_again':5}[k] for k in METHODS];assert expect==pl['selection']==D['sel'][n0,b,j].tolist();near(parts,D['pieces'][n0,b,j]);ds.append(q0('quarter'))
      for key in pred:near(pred[key],pl['score'][key])
     for a,qq in enumerate(routes):
      assert tag('route_issue')==[a,qq];h1=h;ce=0
      if qq>=0:z1,ce=buy(t+1,qq);h1=h.read(qq,z1)
      v=h1.nominate(inc,c+ce);qf=fullq(inc,v);pr=h1.gain(inc,v);nom=tag('nominate');assert nom[:3]==[a,v,qf] and D['nom'][n0,b,j,a]==v;near(nom[3:],[pr,h1.rho]);assert D['mask'][n0,b,j,a]==(v if pr>0 else inc)
      for k in range(2 if train else 1):
       y,cf=buy(t+2+k,qf);post=h1.read(qf,y).gain(inc,v);aout=v if post>0 else inc;ct=c+ce+cf;rr=tag('retained');assert rr[:4]==[a,k,y,cf] and rr[5:]==[aout,ct];near(post,rr[4]);assert D['ac'][n0,b,j,a,k]==aout and D['cost'][n0,b,j,a,k]==ct<=126;tally['whole_decisions']+=1
    qdose.append(ds)
   for b in (0,1):
    for j in range(32 if train else 48):
     ix,tm,raw=tag('future');assert ix==b and tm==j+(64 if train else 128) and tm==raw['t'];receipt(raw,s['r'],s['g']);rf=raw['ref']['bit'];ys=[f.effect(raw['ctrl'][str(v)]['bit'],rf,s['g']) for v in range(4)]
     assert ys==D['y'][n0,b,j].tolist();tally['future_program_trajectories']+=4
   assert tag('end')==s['root'];tally['cases']+=1
   if not train:qsh.append(qdose)
 if not train:
  assert tally['cases']==rd(o/f'exit_{i}.json')['n'];p=o/f'quarter_issued_{i}.npy';assert not p.exists();np.save(p,np.asarray(qsh,'i1'))
 return dict(i=i,phase=phase,counts=tally)
def main():
 o=V/'blind';full=rd(o/'done.json');train=rd(V/'practice'/'done.json');jobs=[(i,ph) for ph in ('blind','practice') for i in range(8)]
 with ProcessPoolExecutor(8) as pp:recs=list(pp.map(readjob,jobs))
 get=lambda p:set.union(*(set(np.load(p/f'data_{i}.npz')['rt']) for i in range(8)));b=get(o);a=get(V/'practice');prev=set()
 for i in range(8):
  prev.update(np.load(PRE/'practice'/f'data_{i}.npz')['root'].tolist())
  with gzip.open(PRE/'field'/f'read_{i}.json.gz','rb') as fp:prev.update(z['root'] for z in json.load(fp))
 assert not (b&a or prev&(a|b));out=dict(utc=time.time(),blind_roots=len(b),practice_roots=len(a),earlier_roots=len(prev),overlap=0,scope='all new blind rows and first two training cases per shard; immutable files digested',sums={ph:sum((Counter(x['counts']) for x in recs if x['phase']==ph),Counter()) for ph in ('blind','practice')},source=dig(Path(__file__)));wr(o/'audit.json',out);print(enc(out),flush=True)
if __name__=='__main__':main()

