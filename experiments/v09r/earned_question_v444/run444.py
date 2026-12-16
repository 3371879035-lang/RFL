from inquiry444 import *
from learn443 import Buyer as Buyer443
METH=('joined','ordinary','linked_context','trained_on_mask','one_stage','same_route_mask','no_s_response','quarter','only_left','always_full','context_left','context_full','v443_half','v443_buyer','mask_left','mask_full')
def buildtables(co,q0,new,normal,cz,reader):
 oldtabs=[co.table(q0,g) for g in GAM];xold=[summarize(co,q0,t,normal,cz) for t in oldtabs];gids=[reader['global_model']['index'],int(choose(xold[3],reader['selected'])),1];banks=[];before=[];later=[];ana=[]
 for gi in gids:
  g=float(GAM[gi]);u,v=new.table(1,g),new.table(2,g);banks.append((u,v));x,y,a=features(new,co,u,v,xold[gi],normal);before.append(x);later.append(y);ana.append(a)
 return oldtabs,np.stack(xold),np.array(gids),banks,np.stack(before),np.stack(later),np.stack(ana)
def run_shard(job):
 i,ph=job;tr=ph=='practice';o=N/ph;L=Library();atlas=BothAtlas(L);cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');reader=rd(OLD/'fit'/'reader_shadow_lock.json')['fit']['margin'];legacy=Buyer443();rows=[];ct=Counter()
 if not tr:
  from fit444 import Policy
  pol=Policy()
 raw=o/f'raw_{i}.jsonl.gz'
 with gzip.open(raw,'xt',encoding='utf8',compresslevel=1) as ff:
  def note(tag,data):ff.write(enc([tag,data])+'\n')
  for src,boards in newcases(i,ph,o,ct):
   root=src['root'];side=source_law(root);x=np.asarray(src['x']);t0=L.task(x);at,cc,ids=atlas.lookup(x);base=t0[3];prior=Expert(at,cfg['k']);mem=prior;old=Expert(t0,cfg['k']);ch=0;note('case',src)
   for jj in range(7):
    v=single(old).nominate(0,0,False) if jj==6 else None;sq=SOURCE[jj] if jj<6 else fullq(0,v);note('source_issue',[2+jj,sq]);z,c,proof=issue(boards[side],2+jj,sq,src['g'],L,base);note('source_read',[z,c,proof]);ch+=c;old=old.updated(sq,z);mem=mem.updated(sq,z)
   I=v if single(old).gain(0,v)>0 else 0;note('carry',[I,ch]);ct['source_steps']+=ch;cross=[]
   for b in range(2):
    board=boards[side^b];vis=[];note('law_for_audit_only',b)
    for rep,t in enumerate((12,22)):
     cv={};cache={}
     def get(tm,sq):
      if (tm,sq) not in cv:
       note('ticket_issue',[tm,sq]);z,c,pr=issue(board,tm,sq,src['g'],L,base);note('ticket_read',[z,c,pr]);cv[tm,sq]=z,c;ct['tickets']+=1;ct['ticket_steps']+=c
      return cv[tm,sq]
     cz,cp=get(t,COMMON);bel=mode(mem,prior,cfg['rho'],'active').read(COMMON,cz);co=Composer(bel,I,cp,cc);q0=co.best(src['r']);new=Signed(co,q0,atlas,ids);oq,_,normal=Splan(bel,I,cp);oldtabs,xold,gids,banks,X,Z,ana=buildtables(co,q0,new,normal,cz,reader)
     note('signed',dict(cp=cp,cz=cz,t=t,normal=oq,normalval=normal,I=I,ab=co.ab,valid=co.valid,q=q0.code(),theta_left=new.th,cut_left=new.cut,hyp_left=new.sh,hyp_joint=new.jh,prices=[new.lp,new.full],gids=gids,tables=[[signature(u),signature(v)] for u,v in banks],legacy=[public_table(co,q0,oldtabs[j]) for j in sorted(set([legacy.g,2]))],X=X,Z=Z,analytic=ana))
     def left():
      if 's' not in cache:
       note('left_issue',[t+1,q0.qi]);l,d,fee=issueleft(board,t+1,q0.qi,src['r']);s=new.bit(d);cache.update(l=l,s=s,lc=fee);note('left_read',[s,fee,d,l.proof()]);ct['left_tickets']+=1;ct['left_steps']+=fee
      return cache['s'],cache['lc']
     def right():
      assert 's' in cache
      if 'z' not in cache:
       note('right_issue',[t+1,q0.qi]);r,d,fee=issueright(cache['l'],board,t+1,q0.qi,src['r']);z=q0.sign(d);cache.update(z=z,rc=fee);note('right_read',[z,fee,d,r.proof()]);ct['right_tickets']+=1;ct['right_steps']+=fee
      return cache['z'],cache['rc']
     def pathway(name,who=0,mode0='gate',fixed=None):
      # Only purchased channels are passed to this arm. Audit/other arms may buy the same physical realization later.
      polread=who if who<2 else 0;policykey='full'+str(polread);gatefeat=polread
      if mode0=='wired':policykey='full2';gatefeat=0
      if mode0=='matching' or mode0=='unconditional':policykey='full0';gatefeat=0
      if mode0=='quarter':policykey='quarter0';gatefeat=0
      if mode0 in ('oldhalf','oldbuyer'):start=float(mode0=='oldhalf') if mode0=='oldhalf' else legacy.predict(xold[legacy.g])
      elif fixed is not None:start=1. if fixed else -1.
      else:start=pol.first(policykey,X[gatefeat],ana[gatefeat],mode0=='one')
      ask=co.valid and start>0;note('open',[name,who,ask,float(start)]);lev=0;nextbid=0.
      if not ask:plan=sign_normal(bel,oq,I,cp,t,get)
      else:
       s,lc=left()
       if fixed is not None:nextbid=1. if fixed==2 else -1.
       elif mode0 in ('oldhalf','oldbuyer','one'):nextbid=1.
       elif mode0=='unconditional':
        ps=banks[gatefeat][0]['p'];nextbid=sum(float(ps[k])*pol.second(policykey,np.r_[Z[gatefeat,k],new.lp/B],ana[gatefeat,3+k]) for k in range(2))
       else:nextbid=pol.second(policykey,np.r_[Z[gatefeat,s],lc/B],ana[gatefeat,3+s])
       more=nextbid>0;note('after_left',[name,s,lc,more,float(nextbid)]);lev=1+int(more)
       if more:
        z,rc=right()
        if mode0 in ('oldhalf','oldbuyer'):
         j=2 if mode0=='oldhalf' else legacy.g;plan=scompose(oldtabs[j],j,z,lc+rc,co)
        else:plan=private_plan(banks[who][1],2*s+z,lc+rc)
       else:plan=private_plan(banks[who][0],s,lc)
      v=int(plan['v']);note('nominate',[name,lev,v,int(plan['mask']),plan['extra']]);z,pay=get(t+2,fullq(I,v));out=finish(plan,z,pay,I,cp);note('seal',[name,out]);return out,lev,[start,nextbid]
     field=None;routes=None;bids=None
     if not tr:
      specs=[(0,'gate',None),(0,'ordinary',0),(1,'gate',None),(0,'wired',None),(0,'one',None),(2,'matching',None),(0,'unconditional',None),(0,'quarter',None),(0,'left',1),(0,'full',2),(1,'left',1),(1,'full',2),(0,'oldhalf',None),(0,'oldbuyer',None),(2,'left',1),(2,'full',2)]
      out=[pathway(name,*spec) for name,spec in zip(METH,specs)];field=np.array([r[0] for r in out]);routes=np.array([r[1] for r in out]);bids=np.array([r[2] for r in out]);O=field[1];levels=np.array([field[[8,9]],field[[10,11]],field[[14,15]]])
     else:
      O=pathway('ordinary',0,'ordinary',0)[0];levels=np.array([[pathway(f'practice_{k}_{lev}',k,'fixed',lev)[0] for lev in (1,2)] for k in range(3)])
     s=cache.get('s',-1);z=cache.get('z',-1);lc=cache.get('lc',0);rc=cache.get('rc',0)
     row=dict(X=X,Z=Z[:,max(0,s)],an=ana,valid=co.valid,s=s,z=z,lc=lc,rc=rc,cp=cp,cz=cz,qi=q0.qi,hypL=new.sh,hypJ=new.jh,gids=gids,ab=co.ab,O=O,levels=levels,vt=np.array([np.r_[u['v'],v['v']] for u,v in banks]))
     if not tr:row.update(field=field,routes=routes,bids=bids)
     vis.append(row);note('end_visit',[t])
    cross.append(vis)
   y=[]
   for b in range(2):
    j=boards[side^b];ys=[];start,n=(80,32) if tr else (160,48)
    for t in range(start,start+n):
     rf,cs=j.obs(t,range(4));ys.append([effect(cs[v]['bit'],rf['bit'],src['g']) for v in range(4)]);note('future',[b,t,j.raw(t)]);ct['future_steps']+=rf['steps']+sum(len(c['sub']) for c in cs.values())
    y.append(ys)
   row=dict(rt=root,inc=I,ch=ch,y=np.asarray(y,'i1'),rules=src['r']);row.update({k:np.asarray([[q[k] for q in v] for v in cross]) for k in cross[0][0]});rows.append(row);note('end',root)
   if len(rows)%120==0:ff.flush();print(ph,i,len(rows),flush=True)
 dp=o/f'data_{i}.npz';assert not dp.exists();np.savez_compressed(dp,**{k:np.stack([r[k] for r in rows]) for k in rows[0]});summary=dict(i=i,n=len(rows),ct=ct,raw=dig(raw),sha=dig(dp));wr(o/f'exit_{i}.json',summary);return summary
def main(ph):
 o=N/ph;o.mkdir();(o/'world').mkdir();meta=dict(utc=time.time(),seed=SEED444,starts=START444,windows=WINDOW444,sources={n:dig(N/n) for n in ('PROTOCOL.md','FIT.md','base444.py','inquiry444.py','run444.py','bank/done.json')},reader=dig(OLD/'fit'/'reader_shadow_lock.json'))
 if ph=='blind':meta.update(fit=dig(N/'fit'/'lock.json'),methods=METH)
 wr(o/'start.json',meta)
 with ProcessPoolExecutor(8) as pool:parts=list(pool.map(run_shard,[(i,ph) for i in range(8)]))
 wr(o/'done.json',dict(utc=time.time(),cases=sum(s['n'] for s in parts),shards=parts));print(enc([z['n'] for z in parts]),flush=True)
if __name__=='__main__':main(sys.argv[1])
