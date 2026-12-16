"""Replay public files only; not a second training or native field."""
from policy445 import *
from audit441 import recon,receipt
from readback437 import check_path
from archive443 import da_raw
def ck(a,b):np.testing.assert_allclose(a,b,rtol=3.e-7,atol=2.e-8)
def shard(job):
 i,ph=job;tr=ph=='practice_b';p=W/ph/f'raw_{i}.jsonl.gz';dp=W/ph/f'data_{i}.npz';m=rd(W/ph/f'exit_{i}.json');assert dig(p)==m['raw'] and dig(dp)==m['data']
 L=Library();at=Atlas(L);cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');ct=Counter()
 with np.load(dp) as z:data=dict(z)
 n=-1
 with gzip.open(p,'rb') as fp:
  for raw0 in fp:
   tag,v=json.loads(raw0)
   if tag=='case':
    n+=1
    if tr and n==2:break
    src=v;assert src['root']==data['rt'][n] and not src['g']&src['original']['bit'];ck(e.packx(src['original'],src['r'],src['g'],src['ties']),src['x'])
    for a0,b0,ref in src['ties']:assert effect(a0,ref,src['g'])==effect(b0,ref,src['g'])
    tt=L.task(src['x']);h0=Expert(tt,cfg['k']);ah=Expert(at.task(np.asarray(src['x']))[0],cfg['k']);mm=ah;bill=0;j=0;fc=[0,0];sealed=[False,False]
   elif tag=='source':
    t,q,z,c,r=v;nom=single(h0).nominate(0,0,False) if j==6 else None;assert q==(SOURCE[j] if j<6 else fullq(0,nom)) and t==j+2;assert recon(src,q,r,t,L,tt[3])==(z,c);h0=h0.updated(q,z);mm=mm.updated(q,z);bill+=c;j+=1;ct['source_receipts']+=1
   elif tag=='carry':
    I=nom if single(h0).gain(0,nom)>0 else 0;assert j==7 and v==[I,bill] and bill==data['ch'][n];hb=mode(mm,ah,cfg['rho'],'active')
   elif tag=='branch':
    b=v;cv={};sigs={};bits={};state={};ordinary={};opens={};scouts={};records={};back={};pending=None
   elif tag=='trial':
    t,q,z,c,pf=v;assert recon(src,q,pf,t,L,tt[3])==(z,c) and (t,q) not in cv;cv[t,q]=(z,c);ct['actual_whole']+=1
   elif tag=='first_signed':sigs['old_first']=v
   elif tag=='first_memory':
    first=records['old_first'];cl=0 if not first[1] else 2 if first[0][0]!=I else 1;fsm=[cl,first[1],*first[2],first[0][2],first[0][0],I];assert fsm==v;ck(v,data['mem'][n,b])
   elif tag=='proposal':
    nm,on,inf,cert=v;assert (22,COMMON) in cv and len(records)==2 and (23,'read') not in state;ck(np.asarray(cert['joint']).sum(1),[1.,1.]);ck(np.asarray(cert['joint']).reshape(2,2,2).sum(2),cert['left']);sigs[nm]=cert;ct['prospective_questions']+=1
   elif tag=='maskcert':sigs['mask']=v
   elif tag=='history_intervention':ck(v[2],data['sw'][n,b])
   elif tag=='open':
    nm,t,go,bid,how=v;opens[nm]=(go,how);assert nm=='old_first' or nm in ARMS
   elif tag in ('Lsample','Rsample'):
    t,qi,d,c,pf=v;a,bp,ttm,end=descriptor(qi,src['r']);key=(t,a,bp,ttm,end);isL=tag=='Lsample';state[t,'read']=True
    ob,fee=check_path(pf,end,a if isL else bp,src['r']);assert fee==c;act=pf['did'][ttm] if c>ttm else None
    if isL:
     assert key not in bits;vec=sidevec(pf['live'],act,ob.get(ttm,[]),ob.get(end,[]));assert d==vec;bits[key]=[vec,c,pf,ob,act,None,None];ct['physical_left']+=1
    else:
     ds,lc,lp,lo,la,_,_=bits[key];assert lp['did'][:ttm]==pf['did'][:ttm] and lp['sub'][:ttm]==pf['sub'][:ttm];vec=make_delta(lp['live'],pf['live'],la,act,lo.get(end,[]),ob.get(end,[]));assert d==vec;bits[key][5:]=[vec,c];ct['physical_right']+=1
   elif tag=='scout':
    name,s,lc,more,bid=v;scouts[name]=(s,lc,more)
   elif tag=='nominate':
    name,t,inc,cand,mask,extra,lev,sz=v;assert pending is None;cz,cp=cv[t,COMMON];learn=hb.read(COMMON,cz) if t==12 else back['plain_first' if name=='ordinary_twice' else 'old_first'].read(COMMON,cz)
    assert inc==(I if t==12 else records['plain_first' if name=='ordinary_twice' else 'old_first'][0][0]);hafter=learn
    if not lev:
     k=(t,'pure' if name=='ordinary_twice' else 'share')
     if k not in ordinary:
      oq,_,_=Splan(learn,inc,cp);p0=sign_normal(learn,oq,inc,cp,t,lambda tm,q:cv[tm,q]);ordinary[k]=p0
     plan=ordinary[k];assert sz==[-1,-1] and (name not in opens or not opens[name][0]);assert [cand,mask,extra]==[plan['v'],plan['mask'],plan['extra']];hafter=plan['h'];flags=None
    else:
     assert opens[name][0] and name in scouts
     based='reform' if name in ('force_reform','force_mask') else 'old_question' if name=='force_old' else name;cert=sigs[based];qi,theta,threshold=cert['q'];kd=(t+1,*descriptor(qi,src['r']));ds,lc,_,_,_,dd,rc=bits[kd];s=int(np.dot(ds,cert['L'][0])>cert['L'][1]+1.e-9);assert scouts[name]==(s,lc,bool(lev==2));z=int(np.dot(dd,theta)>threshold+1.e-9) if lev==2 else -1;assert sz==[s,z] and extra==lc+(rc if lev==2 else 0)
     cell=s if lev==1 else 2*s+z
     if name=='force_mask':sig=sigs['mask'];assert cand==sig['v'][cell] and mask==sig['pre'][cell];flags=sig['keep'][cell]
     else:
      j0=cell+(2 if lev==2 else 0);assert cand==cert['vt'][j0] and mask==cert['pre'][j0];flags=cert['keep'][lev-1][cell]
     ct['decisions_from_bought_reading']+=1
    pending=(name,t,inc,cand,mask,extra,lev,sz,cp,hafter,flags)
   elif tag=='keep':
    name,t,inc,cand,mask,extra,lev,sz,cp,hafter,flags=pending;nm,z,fee,route=v;assert nm==name and (z,fee)==cv[t+2,fullq(inc,cand)];aa=hafter.read(fullq(inc,cand),z);ok=aa.gain(inc,cand)>0 if flags is None else bool(flags[z]);out=[cand if ok else inc,cp+extra+fee,cand,mask];assert out==route and out[1]<=126;records[name]=(out,lev,sz);pending=None;ct['signed_final_trials']+=1
    if t==12:back[name]=aa;ck(out,data['first' if name=='old_first' else 'firstO'][n,b])
    elif not tr:
     ix=ARMS.index(name);ck(out,data['field'][n,b,ix]);assert data['levels'][n,b,ix]==lev;ck(sz,data['sz'][n,b,ix])
    else:ck(out,data['O'][n,b])
    if t==22 and (name=='quarter' or (tr and name=='shared_plain')):sealed[b]=True
   elif tag=='future':
    b,t,r=v;assert all(sealed) and pending is None and t==(100 if tr else 200)+fc[b] and r['t']==t;receipt(r,src['r'],src['g']);x=[effect(r['ctrl'][str(a)]['bit'],r['ref']['bit'],src['g']) for a in range(4)];ck(x,data['y'][n,b,fc[b]])
    if tr and fc[b]%2==0:
     for q in range(24):
      a,bp,tm,en=descriptor(q,src['r']);al=r['ctrl'][str(a)];ar=r['ctrl'][str(bp)];assert sreceipt(al,tm,en)==data['L'][n,b,fc[b]//2,q].tolist() and da_raw(tm,en,al,ar)==data['D'][n,b,fc[b]//2,q].tolist()
     ct['practice_two_channel_descriptors']+=24
    fc[b]+=1;ct['future_4program_tapes']+=1
   elif tag=='end':
    assert src['root']==v and fc==([32,32] if tr else [48,48]);ct['cases']+=1
   else:raise ValueError(tag)
 assert ct['cases']==(min(2,m['n']) if tr else m['n'])
 return ph,ct
def roots_for(p):
 return set(np.concatenate([np.load(p/f'data_{i}.npz')['rt'] for i in range(8)]).tolist())
def main():
 with ProcessPoolExecutor(8) as ex:zs=list(ex.map(shard,[(i,ph) for ph in ('blind','practice_b') for i in range(8)]))
 a=roots_for(W/'practice_b');b=roots_for(W/'blind');old=set()
 for p in (PRE,OLD,P):
  for ph in ('practice','blind'):old.update(roots_for(p/ph))
 assert not(a&b) and not(old&(a|b));assert rd(W/'fit'/'lock.json')['utc']<=rd(W/'blind'/'start.json')['utc'];counts={ph:sum((Counter(c) for k,c in zs if k==ph),Counter()) for ph in ('practice_b','blind')}
 rec=dict(utc=time.time(),counts=counts,prior_roots_checked=len(old),intersection=0,scope='Every blind native trajectory, pre-signed nomination/whole receipt and fee; two complete practice cases per shard plus all file digests; no native re-execution. Not external review.');wr(W/'audit.json',rec);print(enc(rec))
if __name__=='__main__':main()

