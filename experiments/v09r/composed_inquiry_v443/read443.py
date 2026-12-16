"""Read chronological physical records. Does not run the simulator."""
from trial443 import *
from learn443 import Buyer
from audit441 import recon,receipt,next_tag
from readback437 import check_path
def near(x,y):
 a=np.asarray(x);b=np.asarray(y);assert a.shape==b.shape and np.allclose(a,b,rtol=3e-7,atol=2.e-8),(a.shape,b.shape)
def recover(src,assay,entry):
 a,b,tm,end=descriptor(assay.qi,src['r']);z,cap,d,(l,r)=entry;ol,nl=check_path(l,end,a,src['r']);orr,nr=check_path(r,end,b,src['r'])
 assert l['did'][:tm]==r['did'][:tm] and l['sub'][:tm]==r['sub'][:tm]
 for k in range(min(tm+1,len(ol),len(orr))):assert ol[k]==orr[k]
 ll=bool(l['live']);lr=bool(r['live']);da=l['did'][tm] if nl>tm else None;db=r['did'][tm] if nr>tm else None
 vec=make_delta(ll,lr,da,db,ol.get(end,[]),orr.get(end,[]));assert vec==d and nl+nr==cap and assay.sign(np.array(vec))==z;return z,cap
def audit(job):
 i,ph=job;tr=ph=='practice';o=H/ph;shard=rd(o/f'exit_{i}.json');p=o/f'raw_{i}.jsonl.gz';dp=o/f'data_{i}.npz';assert dig(dp)==shard['sha'] and dig(p)==shard['raw'];L=Library();atlas=Atlas(L);cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');c=Counter();buyer=Buyer();legacy=RouteSelector()
 with np.load(dp) as ff:D=dict(ff)
 with gzip.open(p,'rb') as ff:
  seq=iter(map(json.loads,ff));tag=lambda n:next_tag(n,seq)
  for n,frame in enumerate(seq):
   if tr and n==2:break
   ty,s=frame;assert ty=='case' and s['root']==D['rt'][n] and not(s['original']['bit']&s['g']);near(e.packx(s['original'],s['r'],s['g'],s['ties']),s['x'])
   for a,b,k0 in s['ties']:assert effect(a,k0,s['g'])==effect(b,k0,s['g'])
   t1=L.task(s['x']);t2,cc=atlas.task(np.array(s['x']));base=Expert(t1,cfg['k']);old=base;ans=Expert(t2,cfg['k']);mem=ans;fee=0
   for j in range(7):
    v=single(old).nominate(0,0,False) if j==6 else None;q=SOURCE[j] if j<6 else fullq(0,v);assert tag('source_issue')==[j+2,q];z,fee0,raw=tag('source_read');assert recon(s,q,raw,j+2,L,t1[3])==(z,fee0);old=old.updated(q,z);mem=mem.updated(q,z);fee+=fee0
   I=v if single(old).gain(0,v)>0 else 0;assert tag('carry')==[I,fee] and I==D['inc'][n] and fee==D['ch'][n];c['source']+=7
   for b in (0,1):
    assert tag('branch')==b
    for rep,t in enumerate((12,22)):
     cv={}
     def get(tm,q):
      if (tm,q) not in cv:
       assert tag('ticket_issue')==[tm,q];z,co,raw=tag('ticket_read');assert recon(s,q,raw,tm,L,t1[3])==(z,co);cv[tm,q]=(z,co);c['tickets']+=1
      return cv[tm,q]
     cz,cp=get(t,COMMON);h=mode(mem,ans,cfg['rho'],'active').read(COMMON,cz);co=Composer(h,I,cp,cc);q=co.best(s['r']);oQ,wq,vO=Splan(h,I,cp);tabs=[co.table(q,g) for g in GAM];X=np.stack([summarize(co,q,tb,vO,cz) for tb in tabs]);signed=tag('signed');assert signed['t']==t and signed['normal']==oQ and signed['valid']==co.valid;near(X,signed['x']);near(X,D['x'][n,b,rep])
     def checks(a,assay,tb):
      ex=public_table(co,assay,tb);assert a['q'][0]==ex['q'][0] and a['ab']==ex['ab'];near(a['q'][1],ex['q'][1]);near(a['q'][2],ex['q'][2])
      for k in ('opposition','forecast_if_first_wins','forecast_if_second_wins','by_reading_nom','by_last_receipt_keep','value','price','pz'):near(a[k],ex[k])
     for gi,tb in enumerate(tabs):checks(signed['questions'][gi],q,tb)
     if not tr:
      gi=buyer.g;bid=buyer.predict(X[gi]);take=co.valid and bid>0;rawbuy=co.valid and tabs[3]['value']>vO
      assert (gi,take,rawbuy)==(signed['gi'],signed['buy'],signed['rawbuy']);near(bid,signed['bid']);fq=co.foreign(buyer.partner(i,n,rep));ft=co.table(fq,GAM[gi]);checks(signed['yoked'],fq,ft)
      hb=mode(old,base,cfg['rho'],'active').read(COMMON,cz);qs,le,xf,_,_=plan442(hb,s['x'],I,cp,cz);pr,_=legacy.predict(xf);q442=qs[int(np.argmax(np.r_[0,pr['learned']]))];assert signed['legacy']==[q442,qs[0]]
     op=sign_normal(h,oQ,I,cp,t,get)
     def pair(assay,kind):
      j0,tt,co0=tag('paired_issue');assert j0==kind and tt==t+1 and co0[0]==assay.qi;near(co0[1],assay.theta);near(co0[2],assay.cut);c['paired_interventions']+=1
      entry=tag('paired_read');z,pay=recover(s,assay,entry);v=entry[2];c[kind+'_questions']+=1;c[kind+'_actual_action_differed']+=int(v[2]);c[kind+'_public_state_differed_at_stop']+=int(v[0]!=v[1] or any(v[3:]));c[kind+'_both_ended_before_read']+=int(not(v[0] or v[1]));return z,pay
     yz,pc=(pair(q,'own') if co.valid else (-1,0));gs=[scompose(tb,j,yz,pc,co) if co.valid else op for j,tb in enumerate(tabs)];assert yz==D['z'][n,b,rep] and pc==D['extra'][n,b,rep];arms=None
     if not tr:
      fz,fc=(pair(fq,'foreign') if co.valid else (-1,0));yp=scompose(ft,gi,fz,fc,co) if co.valid else op
      arms=[gs[gi] if take else op,op,gs[3] if rawbuy else op,gs[gi],gs[3],gs[1],yp,sign_normal(hb,q442,I,cp,t,get),sign_normal(hb,qs[0],I,cp,t,get),sign_normal(h,wq,I,cp,t,get)]
     ns=tag('nominees');assert ns['ordinary']==[op['v'],op['mask']] and ns['conditional']==[[pl['v'],pl['mask']] for pl in gs];assert ns['arms']==(None if tr else [[pl['v'],pl['mask']] for pl in arms]);near(co.v,ns['witness'])
     actual={int(v):get(t+2,fullq(I,v)) for v in co.v};out=tag('retained')
     def end(pl):
      v=pl['v'];y,pay=actual[v];ok=bool(pl['keep'][y]) if pl['h'] is None else pl['h'].read(fullq(I,v),y).gain(I,v)>0
      return [v if ok else I,cp+pl['extra']+pay,v,pl['mask']]
     near(end(op),D['O'][n,b,rep]);assert out['ordinary']==end(op);near([end(a) for a in gs],D['variants'][n,b,rep]);assert out['conditional']==[end(a) for a in gs]
     if not tr:near([end(a) for a in arms],D['field'][n,b,rep]);assert out['arms']==[end(a) for a in arms];c['matched_trial_decisions']+=len(arms)
     ys=[actual[int(v)][0]%5 for v in co.v];near(ys,D['actual_cf_codes'][n,b,rep])
     for j,tb in enumerate(tabs):
      p0=tb['pm'][max(yz,0)].reshape(3,6,5).sum(1);near(-np.log(p0[np.arange(3),ys]).mean(),D['loss'][n,b,rep,j])
     c['prospective_tables']+=len(gs);c['return_visits']+=1
   for b in (0,1):
    for jj in range(32 if tr else 48):
     j,t,raw=tag('independent_future');assert j==b and t==(64 if tr else 128)+jj and raw['t']==t;receipt(raw,s['r'],s['g']);rf=raw['ref']['bit'];ys=[effect(raw['ctrl'][str(a)]['bit'],rf,s['g']) for a in range(4)];near(ys,D['y'][n,b,jj]);c['future_program_paths']+=4
   assert tag('end')==s['root'];c['cases']+=1
 if not tr:assert c['cases']==shard['n']
 return dict(i=i,ph=ph,counts=c)
def main():
 jobs=[(i,ph) for ph in ('blind','practice') for i in range(8)]
 with ProcessPoolExecutor(8) as pp:rs=list(pp.map(audit,jobs))
 def roots(name,key):return set.union(*(set(np.load(name/f'data_{i}.npz')[key].tolist()) for i in range(8)))
 a=roots(H/'practice','rt');b=roots(H/'blind','rt');old=roots(P/'practice','rt')|roots(P/'blind','rt');pp=P.parent/'earned_revisit_v441';old|=roots(pp/'practice','root')
 for i in range(8):
  with gzip.open(pp/'field'/f'read_{i}.json.gz','rb') as f0:old.update(row['root'] for row in json.load(f0))
 assert not(a&b or (a|b)&old);out=dict(utc=time.time(),new_blind_roots=len(b),new_practice_roots=len(a),earlier_roots_considered=len(old),intersection=0,counts={ph:sum((Counter(r['counts']) for r in rs if r['ph']==ph),Counter()) for ph in ('blind','practice')},scope='all blind, first two practice cases per shard in full, all source shards digested',code=dig(Path(__file__)));wr(H/'blind'/'audit.json',out);print(enc(out),flush=True)
if __name__=='__main__':main()

