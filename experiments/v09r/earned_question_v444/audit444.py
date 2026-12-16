"""Independent readback of cash/chronology; never constructs a simulator session."""
from run444 import *
from fit444 import Policy
from audit441 import next_tag,recon,receipt
from readback437 import check_path
from read443 import near
def single_shard(job):
 i,ph=job;tr=ph=='practice';o=N/ph;pp=o/f'raw_{i}.jsonl.gz';meta=rd(o/f'exit_{i}.json');dp=o/f'data_{i}.npz';assert dig(pp)==meta['raw'] and dig(dp)==meta['sha'];L=Library();atlas=BothAtlas(L);readers=rd(OLD/'fit'/'reader_shadow_lock.json')['fit']['margin'];cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');pol=Policy();legacy=Buyer443();ct=Counter()
 examples=[]
 with np.load(dp) as f0:D=dict(f0)
 with gzip.open(pp,'rb') as fp:
  it=iter(map(json.loads,fp));tag=lambda key:next_tag(key,it)
  for n,(ty,src) in enumerate(it):
   if tr and n==2:break
   assert ty=='case' and src['root']==D['rt'][n] and not(src['g']&src['original']['bit']);near(src['x'],e.packx(src['original'],src['r'],src['g'],src['ties']))
   for a,b,ref in src['ties']:assert effect(a,ref,src['g'])==effect(b,ref,src['g'])
   x=np.asarray(src['x']);oldbank=L.task(x);at,cc,ids=atlas.lookup(x);old=Expert(oldbank,cfg['k']);prior=Expert(at,cfg['k']);mem=prior;sc=0
   for j in range(7):
    v=single(old).nominate(0,0,False) if j==6 else None;q=SOURCE[j] if j<6 else fullq(0,v);assert tag('source_issue')==[j+2,q];z,c,raw=tag('source_read');assert recon(src,q,raw,j+2,L,oldbank[3])==(z,c);old=old.updated(q,z);mem=mem.updated(q,z);sc+=c;ct['source_receipts']+=1
   I=v if single(old).gain(0,v)>0 else 0;assert tag('carry')==[I,sc] and sc==D['ch'][n] and I==D['inc'][n]
   for b in range(2):
    assert tag('law_for_audit_only')==b
    for rep,t in enumerate((12,22)):
     ik=(n,b,rep);cv={};cache={}
     def get(tm,q):
      if (tm,q) not in cv:
       assert tag('ticket_issue')==[tm,q];z,c,raw=tag('ticket_read');assert recon(src,q,raw,tm,L,oldbank[3])==(z,c);cv[tm,q]=(z,c);ct['physical_regular']+=1
      return cv[tm,q]
     cz,cp=get(t,COMMON);h=mode(mem,prior,cfg['rho'],'active').read(COMMON,cz);co=Composer(h,I,cp,cc);q=co.best(src['r']);new=Signed(co,q,atlas,ids);oq,_,normal=Splan(h,I,cp);oldtabs,xold,gids,banks,X,Z,an=buildtables(co,q,new,normal,cz,readers)
     sgn=tag('signed');assert sgn['t']==t and sgn['normal']==oq and sgn['I']==I and sgn['valid']==co.valid and sgn['q'][0]==q.qi;near(q.theta,sgn['q'][1]);near(q.cut,sgn['q'][2])
     for key,vv in [('theta_left',new.th),('cut_left',new.cut),('hyp_left',new.sh),('hyp_joint',new.jh),('prices',[new.lp,new.full]),('gids',gids),('X',X),('Z',Z),('analytic',an)]:near(sgn[key],vv)
     near(X,D['X'][ik]);near(gids,D['gids'][ik]);near(an,D['an'][ik]);near([cp,cz],[D['cp'][ik],D['cz'][ik]])
     for j,(l0,l1) in enumerate(banks):
      for jj,u in enumerate((l0,l1)):
       for k,vv in signature(u).items():near(vv,sgn['tables'][j][jj][k])
     for t0,g in zip(sgn['legacy'],sorted(set([2,legacy.g]))):
      kk=public_table(co,q,oldtabs[g]);near(t0['by_reading_nom'],kk['by_reading_nom']);near(t0['by_last_receipt_keep'],kk['by_last_receipt_keep'])
     a0,b0,tm,limit=descriptor(q.qi,src['r'])
     def getL():
      if 's' not in cache:
       assert tag('left_issue')==[t+1,q.qi];s,c,vec,pf=tag('left_read');ob,l=check_path(pf,limit,a0,src['r']);ad=pf['did'][tm] if l>tm else None;vv=sidevec(pf['live'],ad,ob.get(tm,[]),ob.get(limit,[]));assert vec==vv and l==c and new.bit(vec)==s;cache.update(s=s,lc=c,lob=ob,left=pf,ad=ad);ct['physical_left']+=1
      return cache['s'],cache['lc']
     def getR():
      assert 's' in cache
      if 'z' not in cache:
       assert tag('right_issue')==[t+1,q.qi];z,c,vec,pf=tag('right_read');ob,l=check_path(pf,limit,b0,src['r']);bd=pf['did'][tm] if l>tm else None;left=cache['left'];lob=cache['lob'];vv=make_delta(left['live'],pf['live'],cache['ad'],bd,lob.get(limit,[]),ob.get(limit,[]));assert left['did'][:tm]==pf['did'][:tm] and left['sub'][:tm]==pf['sub'][:tm]
       for k in range(min(tm+1,len(ob),len(lob))):assert ob[k]==lob[k]
       assert vec==vv and l==c and q.sign(np.asarray(vec))==z;cache.update(z=z,rc=c);ct['physical_right']+=1
      return cache['z'],cache['rc']
     def replay(name,who,mode0,fixed):
      fr=0 if who==2 else who;key='full'+str(fr)
      if mode0=='wired':key='full2'
      if mode0=='quarter':key='quarter0'
      if mode0=='oldhalf':start=1.
      elif mode0=='oldbuyer':start=legacy.predict(xold[legacy.g])
      elif fixed is not None:start=1. if fixed else -1.
      else:start=pol.first(key,X[fr],an[fr],mode0=='one')
      ask=bool(co.valid and start>0);op=tag('open');assert op[:3]==[name,who,ask];near(op[3],start);lev=0;sec=0.
      if not ask:pl=sign_normal(h,oq,I,cp,t,get)
      else:
       s,lc=getL();test_both=[pol.second(key,np.r_[Z[fr,k],lc/B],an[fr,3+k]) for k in range(2)] if name in ('joined','linked_context','quarter') else None
       if fixed is not None:sec=1. if fixed==2 else -1.
       elif mode0 in ('oldhalf','oldbuyer','one'):sec=1.
       elif mode0=='unconditional':sec=sum(banks[fr][0]['p'][k]*pol.second(key,np.r_[Z[fr,k],new.lp/B],an[fr,3+k]) for k in range(2))
       else:sec=pol.second(key,np.r_[Z[fr,s],lc/B],an[fr,3+s])
       more=bool(sec>0);part=tag('after_left');assert part[:4]==[name,s,lc,more];near(part[4],sec);lev=1+int(more)
       if test_both is not None:
        ct[name+'_bought']+=1;ct[name+'_opposite_bit_would_change_continuation_at_same_fee']+=int((test_both[0]>0)!=(test_both[1]>0))
       if more:
        z,rc=getR()
        if mode0 in ('oldhalf','oldbuyer'):
         g=2 if mode0=='oldhalf' else legacy.g;pl=scompose(oldtabs[g],g,z,lc+rc,co)
        else:pl=private_plan(banks[who][1],2*s+z,lc+rc)
       else:pl=private_plan(banks[who][0],s,lc)
      v=int(pl['v']);assert tag('nominate')==[name,lev,v,int(pl['mask']),pl['extra']];z,c=get(t+2,fullq(I,v));keep=bool(pl['keep'][z]) if pl['h'] is None else bool(pl['h'].read(fullq(I,v),z).gain(I,v)>0);out=[v if keep else I,cp+pl['extra']+c,v,int(pl['mask'])];assert tag('seal')==[name,out];ct['signed_and_confirmed']+=1
      if name=='joined' and ask and not examples and ((test_both[0]>0)!=(test_both[1]>0)):
       examples.append(dict(criterion='first paid main visit in shard where the two possible scout bits would change decision at the actual same left price; no filtering by future',shard=i,cell=[n,b,rep],root=src['root'],I=I,gamma=float(GAM[gids[0]]),hypotheses=co.ab,P_s_one=new.sh[:,1],intervention=descriptor(q.qi,src['r']),bid_if_left_zero_one=test_both,actual_left=s,paid_left=lc,route=lev,actual_pair_bit=cache.get('z') if more else None,nom_by_left=banks[0][0]['v'],nom_by_joint=banks[0][1]['v'],keep=out,ordinary=D['O'][ik],held_future_means=D['y'][n,b].mean(0)))
      return out,lev,[start,sec]
     if tr:
      out=replay('ordinary',0,'ordinary',0)[0];near(out,D['O'][ik])
      for k in range(3):
       for j in (1,2):near(replay(f'practice_{k}_{j}',k,'fixed',j)[0],D['levels'][ik][k,j-1])
     else:
      specs=[(0,'gate',None),(0,'ordinary',0),(1,'gate',None),(0,'wired',None),(0,'one',None),(2,'matching',None),(0,'unconditional',None),(0,'quarter',None),(0,'left',1),(0,'full',2),(1,'left',1),(1,'full',2),(0,'oldhalf',None),(0,'oldbuyer',None),(2,'left',1),(2,'full',2)]
      for k,(name,args) in enumerate(zip(METH,specs)):
       out,lev,bids=replay(name,*args);near(out,D['field'][ik][k]);assert lev==D['routes'][ik][k];near(bids,D['bids'][ik][k])
     s=cache.get('s',-1);assert (s,cache.get('z',-1),cache.get('lc',0),cache.get('rc',0))==(D['s'][ik],D['z'][ik],D['lc'][ik],D['rc'][ik]);near(Z[:,max(0,s)],D['Z'][ik]);assert tag('end_visit')==[t];ct['visits']+=1
   for b in range(2):
    for jj in range(32 if tr else 48):
     bb,t,pf=tag('future');assert bb==b and t==(80 if tr else 160)+jj and t==pf['t'];receipt(pf,src['r'],src['g']);y=[effect(pf['ctrl'][str(v)]['bit'],pf['ref']['bit'],src['g']) for v in range(4)];near(y,D['y'][n,b,jj]);ct['future_complete_programs']+=4
   assert tag('end')==src['root'];ct['cases']+=1
 if not tr:assert ct['cases']==meta['n']
 return (ph,ct,examples)
def main():
 jobs=[(i,ph) for ph in ('blind','practice') for i in range(8)]
 with ProcessPoolExecutor(8) as pool:rs=list(pool.map(single_shard,jobs))
 def roots(d):
  st=set()
  for i in range(8):
   with np.load(d/f'data_{i}.npz') as z:st.update(z['rt'].tolist())
  return st
 a,b=roots(N/'practice'),roots(N/'blind');old=roots(OLD/'practice')|roots(OLD/'blind')|roots(P/'practice')|roots(P/'blind');assert not((a&b) or ((a|b)&old));lock=rd(N/'fit'/'lock.json');assert all(m['fit2_fit1_intersection']==0 for m in lock['models'].values());assert lock['utc']<=rd(N/'blind'/'start.json')['utc']
 first=next((e0[0] for ph,_,e0 in rs if ph=='blind' and e0),None)
 out=dict(utc=time.time(),roots=[len(a),len(b)],old_roots_compared=len(old),intersections=0,counts={ph:sum((Counter(c) for k,c,_ in rs if k==ph),Counter()) for ph in ('blind','practice')},first_changed_continuation=first,coverage='all blind raw, two full practice cases per shard, every new shard checksum',code=dig(Path(__file__)));wr(N/'audit.json',out);print(enc(out),flush=True)
if __name__=='__main__':main()
