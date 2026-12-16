from field437b import *
from readback437 import check_path,extension,eq,by,next_tag,receipt
def worker(i):
 bank,k=frozen();strength=rd(HERE/'strength.json');al,be=strength['alpha'],strength['beta'];o=HERE/'field';p=o/f'run_{i}.jsonl.gz';assert dig(p)==rd(o/f'exit_{i}.json')['sha'];rows=[]
 with gzip.open(p,'rb') as fp:
  seq=iter(map(json.loads,fp));tag=lambda x:next_tag(x,seq)
  for name,value in seq:
   assert name=='case';q,ties,d,v0=value;r=q['r'];g=q['g'];lo,hi=ED[d];t,fr,to=r[d//2];assert not q['original']['bit']&g
   for u,z in enumerate(ties):
    assert z['t']==u and V[receipt(z,r,g)[1][3]]==0 and q['ties'][u]==[z['ctrl']['0']['bit'],z['ctrl']['3']['bit'],z['ref']['bit']]
   x=e.packx(q['original'],r,g,q['ties']);np.testing.assert_array_equal(q['x'],x);s=bank.scene(x,k);assert d==s.initial()[0] and v0==bare(s)
   init=tag('issue');l,h=init['prefix'];a,na=check_path(l,t+1,lo,r);b,nb=check_path(h,t+1,hi,r);assert l['sub'][:t]==h['sub'][:t] and l['did'][:t]==h['did'][:t] and all(b[j]==v for j,v in a.items() if j<=t)
   m=birth(l['sub'][t] if na>t else None,fr,l['did'][t] if na>t else None,h['did'][t] if nb>t else None,a.get(t+1),b.get(t+1));base=na+nb;assert (m,base)==(init['m'],init['base']);s.first(d,m);qs,models,ticket=policies(s,al,be);qs['ordinary']=PR+v0-1;eq(qs,init['q']);eq(ticket,init['ticket']);needed=set(qs.values());zs={};price={}
   for dt in sorted({LAGS[j//9] for j in needed if j<WAIT}):
    lag,fl,fh=tag('paid_wait');assert dt==lag;extension(l,fl);extension(h,fh);ll,nl=check_path(fl,t+dt,lo,r);hh,nh=check_path(fh,t+dt,hi,r);z=reading(b.get(t),ll.get(t+dt),hh.get(t+dt))
    for j in needed:
     if j<WAIT and LAGS[j//9]==dt:zs[j]=z[j%9];price[j]=nl+nh-base
   raw,obs,pr=tag('paid_new');assert raw['t']==11;ed,c,bill=receipt(raw,r,g)
   for j in sorted(needed):
    if j<WAIT:continue
    if j<PR:edge=EDGEQ[j-SW];zs[j]=ed[edge]//12;price[j]=bill(ED[edge])
    else:v=j-PR+1;zs[j]=c[v];price[j]=bill((0,v))
   assert zs==by(obs) and price==by(pr);nom,fo=tag('nominate');st={};raw,z=tag('confirmation');assert raw['t']==12;_,c,bill=receipt(raw,r,g);assert c==by(z) and set(c)==set(nom.values());out=tag('keep')
   for name in NAMES:
    mo=models[name];iq=qs[name];wa,nn=mo.update(mo.prior,mo.nn,v0,zs[iq]) if name=='ordinary' else mo.observe(iq,zs[iq],name=='masked')
    v=mo.nominate(wa,nn)[0];assert v==nom[name];eq((mo.forecast(wa,nn)@EYE).tolist(),fo[name]);ww,n2=mo.update(wa,nn,v,c[v]);eq(dict(act=mo.leave(ww,n2,v),p=(mo.forecast(ww,n2)@EYE).tolist(),steps=price[iq]+bill((0,v))+(0 if name=='ordinary' else base)),out[name])
   Y=[]
   for tt in range(40,88):
    raw,es,cs=tag('held');assert raw['t']==tt and set(raw['ctrl'])=={'0','1','2','3'};eds,cy,_=receipt(raw,r,g);assert es==[eds[j] for j in range(4)] and cs==[cy[j] for j in (1,2,3)];Y.append(cs)
   assert tag('end')==q['root'];y=np.array(Y);sg=EFFECT[y];tot=np.concatenate((np.zeros((1,2)),D[y].mean(0)),axis=0);net=tot[:,0]-tot[:,1];zrows={};ll=lambda p:-np.log(np.maximum(np.asarray(p)[np.arange(3)[None,:],sg],1e-18)).mean()
   for name in NAMES:
    lk=out[name];v=nom[name];a=lk['act'];iq=qs[name];zrows[name]=dict(q=iq,mode=mode(iq),act=a,nom=v,net=float(net[a]),g=float(tot[a,0]),l=float(tot[a,1]),diag=float(ll(fo[name])),final=float(ll(lk['p'])),steps=lk['steps'],pkeep=int(net[v]>0 and a!=0),nkeep=int(net[v]<0 and a!=0),pnom=int(net[v]>0),nnom=int(net[v]<0))
   rows.append(dict(root=q['root'],source=[q['i'],q['k'],q['w'],q['h']],arms=zrows))
 assert len(rows)==rd(o/f'exit_{i}.json')['n'];return rows
def main():
 o=HERE/'field';assert rd(o/'done.json')['workers']
 with ProcessPoolExecutor(8) as p:parts=list(p.map(worker,range(8)))
 rows=sum(parts,[]);ids,inv,ct=np.unique([r['root'] for r in rows],return_inverse=True,return_counts=True);past=set(np.load(BASE/'fit'/'all_id.npy').tolist())
 for p in rd(BASE/'field'/'readback.json')['parts']:
  with gzip.open(BASE/'field'/f"read_{p['i']}.json.gz",'rb') as f:past.update(z['root'] for z in json.load(f))
 assert not past.intersection(ids.tolist());rep=np.random.default_rng(437141).integers(len(ids),size=(3200,len(ids)));wt=1/ct[inv]
 def ci(a,mask=None):
  mask=np.ones(len(a)) if mask is None else mask
  d=np.bincount(inv,weights=wt*a*mask);n=np.bincount(inv,weights=wt*mask)
  if n.sum()==0:return None
  ds=d[rep].sum(1);ns=n[rep].sum(1);return [float(d.sum()/n.sum()),*map(float,np.quantile(ds[ns>0]/ns[ns>0],[.025,.975]))]
 each=lambda a,k:np.array([r['arms'][a][k] for r in rows]);summary={};mask=each('old','q')<WAIT
 for a in NAMES:
  z={k:ci(each(a,k))[0] for k in ('net','g','l','diag','final','steps')};z['routes']=dict(Counter(each(a,'mode').tolist()))
  z.update({k:int(each(a,k).sum()) for k in ('pkeep','nkeep','pnom','nnom')});summary[a]=z
 comp={}
 for a,b in [('read_only','old'),('read_and_choose','read_only'),('read_and_choose','old'),('read_and_choose','ordinary'),('read_and_choose','masked')]:
  v=each(a,'net')-each(b,'net');ch=each(a,'act')!=each(b,'act');l=each(b,'diag')-each(a,'diag')
  comp[a+'__'+b]=dict(net=ci(v),diag_loss_gain=ci(l),final_loss_gain=ci(each(b,'final')-each(a,'final')),steps=ci(each(a,'steps')-each(b,'steps')),changed_q=int((each(a,'q')!=each(b,'q')).sum()),changed_act=int(ch.sum()),help_hurt_equal=[int((ch&(v>1e-13)).sum()),int((ch&(v< -1e-13)).sum()),int((ch&(abs(v)<1e-13)).sum())],on_oldwait_prediction=ci(l,mask),on_oldwait_net=ci(v,mask))
 out=dict(n=len(rows),roots=len(ids),overlap=0,oldwait=int(mask.sum()),arms=summary,comparisons=comp,calibration=rd(HERE/'strength.json'),native=rd(o/'done.json'),source=dig(Path(__file__)),protocol=dig(HERE/'PROTOCOL.md'));wr(HERE/'result.json',out)
 with gzip.open(HERE/'per_case.json.gz','xt',encoding='utf8',compresslevel=4) as h:h.write(enc(rows))
if __name__=='__main__':main()

