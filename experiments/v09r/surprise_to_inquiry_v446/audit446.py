"""Read actual receipts and time order, not a second environment run."""
from native446b import ARMS
from questions446 import *
from gates446b import routes
from audit441 import recon,receipt
from readback437 import check_path
def ck(x,y):np.testing.assert_allclose(x,y,rtol=5e-6,atol=5e-7)
def one(job):
 ph,i=job;tr=ph=='practice_valid';o=BASE/ph;m=rd(o/f'exit_{i}.json');p=o/f'raw_{i}.jsonl.gz';dp=o/f'data_{i}.npz';assert dig(p)==m['raw'] and dig(dp)==m['data'];L=Library();atlas=BothAtlas(L);cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json')
 if not tr:gates=rd(BASE/'buyer'/'lock.json')['models']
 with np.load(dp) as f:d=dict(f)
 n=-1;ct=Counter()
 with gzip.open(p,'rb') as fp:
  for row in fp:
   tag,v=json.loads(row)
   if tag=='case':
    n+=1
    if tr and n==2:break
    src=v;assert src['root']==d['rt'][n] and not src['g']&src['original']['bit'];ck(e.packx(src['original'],src['r'],src['g'],src['ties']),src['x'])
    for a,b,rf in src['ties']:assert effect(a,rf,src['g'])==effect(b,rf,src['g'])
    tt=L.task(src['x']);old=Expert(tt,cfg['k']);at,cc,ids=atlas.lookup(np.asarray(src['x']));prior=Expert(at,cfg['k']);mem=prior;sc=0;j=0;fin=[0,0];nfuture=[0,0]
   elif tag=='source':
    t,q,z,c,raw=v;v0=single(old).nominate(0,0,False) if j==6 else None;assert t==2+j and q==(SOURCE[j] if j<6 else fullq(0,v0)) and recon(src,q,raw,t,L,tt[3])==(z,c);old=old.updated(q,z);mem=mem.updated(q,z);j+=1;sc+=c;ct['source']+=1
   elif tag=='carry':
    I=v0 if single(old).gain(0,v0)>0 else 0;assert j==7 and v==[I,sc];hb=mode(mem,prior,cfg['rho'],'active')
   elif tag=='branch':
    b=v;cv={};bits={};sigs={};records={};back={};cache={};scouts={};chosen={};opens={};pending=None;gotX=[];fcast=None;E=None
   elif tag=='trial':
    t,q,z,c,raw=v;assert (t,q) not in cv and recon(src,q,raw,t,L,tt[3])==(z,c);cv[t,q]=z,c;ct['measured_whole']+=1
   elif tag=='first_signed':
    sigs['first'],fcast=v;cz,cp=cv[12,COMMON];co1=Composer(hb.read(COMMON,cz),I,cp,cc);q=co1.foreign(sigs['first']['q']);S=Signed(co1,q,atlas,ids);T=S.table(2,.5);pk=(T['keep']*T['p_confirmation']).sum(1);sgn=np.asarray([sg(I,int(vv)) for vv in T['v']])[:,None];vals=sgn*VAL;py=np.stack([(T['p_confirmation']*(vals==j)).sum(1) for j in range(-2,3)],1)
    for x,y in ((T['v'],fcast['noms']),(T['p'],fcast['reading_p']),(S.jh,fcast['hyp']),(pk,fcast['pkeep']),(py,fcast['effect_p']),(py@np.arange(-2,3),fcast['mean'])):ck(x,y)
   elif tag=='earned_memory':
    published,raw=v;out,l,sz,last=records['first'];z=np.zeros((4,DE))
    if l:
     s0,z0=sz;cell=2*s0+z0;v1=out[2];ret=int(out[0]==v1);py=np.array(fcast['reading_p']);hd=np.array(fcast['hyp']);ab=fcast['ab'];err=int(sg(I,v1)*VAL[last]);ee=fcast['mean'][cell];pk=fcast['pkeep'][cell];ck(raw,[err,ee,ret,pk]);assert v1==fcast['noms'][cell]
     for a in range(4):
      vsg=int(a==v1)-int(a==I);hsg=int(a==ab[0])-int(a==ab[1]);dv=hd[0]-hd[1];z[a]=[1,2*ret-1,vsg*(err-ee)/2,vsg*(ret-pk),hsg*(s0-sum(py[2:])),hsg*(z0-py[1]-py[3]),hsg*(dv[cell]-py@dv)]
     ct['signed_observation_error']+=1
    else:assert raw is None
    E=z;ck(z,published);ck(z,d['E'][n,b])
   elif tag=='second_public':
    assert E is not None and len(records)==2;cz,cp,i2,oq,no,valid,adv=v;assert cv[22,COMMON]==(cz,cp) and i2==records['first'][0][0];hf=back['first'].read(COMMON,cz);co=Composer(hf,i2,cp,cc);assert valid==co.valid;ck(adv,co.adv);ck(adv,d['prior'][n,b])
    if not tr:
     l0,d0=free(co,atlas,ids);ck(l0,d['freeL'][n,b]);ck(d0,d['freeD'][n,b])
   elif tag=='propose':
    k,og,info,x,cert=v;assert k==len(gotX) and not any(t==23 for t,q in cv) and not any(j[0]==23 for j in bits);sigs[k]=cert;ck(np.asarray(cert['joint']).reshape(2,2,2).sum(2),cert['left']);ck(np.asarray(cert['joint']).sum(1),[1.,1.]);ck(x,d['X'][n,b,k]);ck(cert['vt'],d['vt'][n,b,k]);assert og==d['origin'][n,b,k];gotX.append(x);ct['signed_second_questions']+=1
   elif tag=='mute_innovation':ck(v[2],d['offset'][n,b])
   elif tag=='bids':
    X=np.asarray(gotX);ex=[routes(gates,X,E,d['same'][n,b],co.valid,k) for k in ('innovation','pool','status','mislinked')];dose=routes(gates,X,E,d['same'][n,b],co.valid,'innovation','quarter')
    for (jj,pr),(j2,p2) in zip([*ex,dose],[*v[0],v[1]]):assert jj==j2;ck(pr,p2)
   elif tag=='previous':sigs[-2]=v
   elif tag=='masked':masks=v
   elif tag=='chosen':
    name,k=v;assert not tr and name==ARMS[len(chosen)] and k==d['choice'][n,b,ARMS.index(name)];chosen[name]=k
   elif tag=='open':
    name,t,go,bid,how=v;opens[name]=go
   elif tag in ('Lsample','Rsample'):
    t,q,vec,c,pf=v;a,bp,tm,en=descriptor(q,src['r']);key=(t,a,bp,tm,en);left=tag=='Lsample';ob,l=check_path(pf,en,a if left else bp,src['r']);assert l==c;act=pf['did'][tm] if c>tm else None
    if left:
     assert key not in bits;vv=sidevec(pf['live'],act,ob.get(tm,[]),ob.get(en,[]));assert vv==vec;bits[key]=[vec,c,pf,ob,act,None,None];ct['actual_left']+=1
    else:
     V,cl,lp,lo,la,_,_=bits[key];assert lp['did'][:tm]==pf['did'][:tm] and lp['sub'][:tm]==pf['sub'][:tm];assert vec==make_delta(lp['live'],pf['live'],la,act,lo.get(en,[]),ob.get(en,[]));bits[key][5:]=[vec,c];ct['actual_right']+=1
   elif tag=='scout':
    name,s,lc,more,bid=v;scouts[name]=(s,lc,more)
   elif tag=='nominate':
    name,t,inc,can,mask,extra,lev,sz=v;assert pending is None;cz,cp=cv[t,COMMON];key='first_ordinary' if name=='ordinary_twice' else 'first';learn=(hb if t==12 else back[key]).read(COMMON,cz);assert inc==(I if t==12 else records[key][0][0]);after=learn;flag=None
    if lev==0:
     pkey=(t,key)
     if pkey not in cache:
      qn,_,_=Splan(learn,inc,cp);cache[pkey]=sign_normal(learn,qn,inc,cp,t,lambda tm,q:cv[tm,q])
     plan=cache[pkey];assert [can,mask,extra]==[plan['v'],plan['mask'],plan['extra']] and sz==[-1,-1];after=plan['h']
    else:
     rno=int(name[9:]) if tr and t==22 else chosen.get(name,0)
     sig=sigs['first'] if t==12 else sigs[-2 if rno==-2 else rno-1];qi,wd,td=sig['q'];kd=(t+1,*descriptor(qi,src['r']));ds,lc,_,_,_,dv,rc=bits[kd];ls=int(ds@np.asarray(sig['L'][0])>sig['L'][1]+1.e-9);zs=int(dv@np.asarray(wd)>td+1.e-9) if lev==2 else -1
     assert scouts[name]==(ls,lc,lev==2) and [ls,zs]==sz and extra==lc+(rc if lev==2 else 0);cell=2*ls+zs if lev==2 else ls
     if name=='same_paid_mask':ss=masks[lev-1];assert can==ss['v'][cell] and mask==ss['pre'][cell];flag=ss['keep'][cell]
     else:
      j0=2+cell if lev==2 else cell;assert [can,mask]==[sig['vt'][j0],sig['pre'][j0]];flag=sig['keep'][lev-1][cell]
     ct['earned_read_decisions']+=1
    pending=name,t,inc,can,mask,extra,lev,sz,cp,after,flag
   elif tag=='keep':
    name,t,inc,can,mask,extra,lev,sz,cp,after,flag=pending;nm,z,cost,out=v;assert nm==name and cv[t+2,fullq(inc,can)]==(z,cost);hh=after.read(fullq(inc,can),z);ok=hh.gain(inc,can)>0 if flag is None else bool(flag[z]);assert out==[can if ok else inc,cp+extra+cost,can,mask] and out[1]<=126;records[name]=out,lev,sz,z;pending=None;ct['final_decisions']+=1
    if t==12:back[name]=hh;ck(out,d['first' if name=='first' else 'firstO'][n,b])
    else:
     j=int(name[9:]) if tr else ARMS.index(name);ck(out,d['route'][n,b,j]);assert lev==d['levels'][n,b,j];ck(sz,d['reads'][n,b,j]);fin[b]+=1
   elif tag=='future':
    b,t,raw=v;assert fin==([5,5] if tr else [len(ARMS)]*2) and pending is None and t==nfuture[b]+(110 if tr else 220) and raw['t']==t;receipt(raw,src['r'],src['g']);ys=[effect(raw['ctrl'][str(a)]['bit'],raw['ref']['bit'],src['g']) for a in range(4)];ck(ys,d['y'][n,b,nfuture[b]]);nfuture[b]+=1;ct['four_program_future_tapes']+=1
   elif tag=='end':
    assert v==src['root'] and nfuture==([32,32] if tr else [48,48]);ct['cases']+=1
   else:raise ValueError(tag)
 assert ct['cases']==(2 if tr else m['n']);return ph,ct
def main():
 jobs=[(ph,i) for ph in ('blind','practice_valid') for i in range(8)]
 with ProcessPoolExecutor(8) as pp:r=list(pp.map(one,jobs))
 counts={ph:sum((Counter(c) for k,c in r if ph==k),Counter()) for ph in ('blind','practice_valid')}
 assert rd(BASE/'generator'/'lock.json')['utc']<=rd(BASE/'practice_valid'/'start.json')['utc'] and rd(BASE/'buyer'/'lock.json')['utc']<=rd(BASE/'blind'/'start.json')['utc']
 rec=dict(utc=time.time(),counts=counts,scope='Every blind route: real left/right/whole evidence, whole decisions, pre-signed first-event forecast, acquired innovation, bids, nominal/prices + future; 2 complete practice cases per shard plus every shard digest. No second native execution.');wr(BASE/'audit.json',rec);print(enc(rec))
if __name__=='__main__':main()

