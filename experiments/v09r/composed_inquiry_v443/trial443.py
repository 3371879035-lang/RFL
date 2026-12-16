from composer443 import *
from cohort443 import cases,STARTS,WINDOWS
from engine442 import make_plan as plan442,ranking
from infer442 import RouteSelector
from world441 import effect
METHODS=('learned','ordinary','raw_gate','forced','forced_raw','mask','yoked','v442','ordinary442','whole_again')
def Splan(h,I,cp):
 ds=h.scores(I,cp,[-1,*range(4,10)]);o=ranking(ds,[-1,*range(4,10)]);ww=ranking(ds,range(4,10));return o,ww,ds[o]['value']
def sign_normal(h,oq,I,cp,t,get):
 extra=0;z=None
 if oq>=0:z,extra=get(t+1,oq);h=h.read(oq,z)
 v=h.nominate(I,cp+extra);return dict(v=v,extra=extra,h=h,mask=v if h.gain(I,v)>0 else I,oq=oq)
def scompose(tab,g,z,c,com):
 j=int(np.flatnonzero(com.v==tab['v'][z])[0]);v=int(tab['v'][z]);pre=(tab['pm'][z,j]@VAL)*sg(com.I,v);return dict(v=v,extra=c,h=None,keep=tab['keep'][z],mask=v if pre>0 else com.I,oq=11)
def finish(plan,y,price,I,cp):
 v=plan['v'];h=plan['h'];keep=bool(plan['keep'][y]) if h is None else bool(h.read(fullq(I,v),y).gain(I,v)>0);C=cp+plan['extra']+price;assert C<=126
 return [v if keep else I,C,v,int(plan['mask'])]
def collect(job):
 i,ph=job;train=ph=='practice';o=H/ph;L=Library();A=Atlas(L);cfg=rd(P.parent/'earned_revisit_v441'/'fit'/'lock.json');k=cfg['k'];rho=cfg['rho'];rows=[];ct=Counter()
 if not train:
  from learn443 import Buyer
  fitted=Buyer();old442=RouteSelector()
 p=o/f'raw_{i}.jsonl.gz'
 with gzip.open(p,'xt',encoding='utf8',compresslevel=1) as fp:
  def note(ty,data):fp.write(enc([ty,data])+'\n')
  for src,boards in cases(i,ph,o,ct):
   root=src['root'];side=source_law(root);oldtask=L.task(src['x']);atask,content=A.task(np.asarray(src['x']));base=oldtask[3];oldbase=Expert(oldtask,k);old=oldbase;ab=Expert(atask,k);learn=ab;ch=0;note('case',src)
   for j in range(7):
    v=single(old).nominate(0,0,False) if j==6 else None;q=SOURCE[j] if j<6 else fullq(0,v);note('source_issue',[2+j,q]);z,c,raw=issue(boards[side],2+j,q,src['g'],L,base);note('source_read',[z,c,raw]);old=old.updated(q,z);learn=learn.updated(q,z);ch+=c
   I=v if single(old).gain(0,v)>0 else 0;note('carry',[I,ch]);ct['source_billed']+=ch;streams=[]
   for b in (0,1):
    board=boards[side^b];vis=[];note('branch',b)
    for rep,t in enumerate((12,22)):
     cv={}
     def get(tm,q):
      if (tm,q) not in cv:
       note('ticket_issue',[tm,q]);z,c,raw=issue(board,tm,q,src['g'],L,base);note('ticket_read',[z,c,raw]);cv[tm,q]=(z,c);ct['distinct_ticket_bills']+=c;ct['distinct_tickets']+=1
      return cv[tm,q]
     cz,cp=get(t,COMMON);h=mode(learn,ab,rho,'active').read(COMMON,cz);comp=Composer(h,I,cp,content);q=comp.best(src['r']);oq,wq,vO=Splan(h,I,cp);tabs=[comp.table(q,g) for g in GAM];X=np.stack([summarize(comp,q,tb,vO,cz) for tb in tabs]);notes=dict(t=t,valid=comp.valid,cz=cz,cp=cp,rho=h.rho,normal=oq,normal_value=vO,questions=[public_table(comp,q,ta) for ta in tabs],x=X)
     if not train:
      gi=fitted.g;bid=fitted.predict(X[gi]);buy=bool(comp.valid and bid>0);rawbuy=bool(comp.valid and tabs[3]['value']>vO);qf=comp.foreign(fitted.partner(i,len(rows),rep));ft=comp.table(qf,GAM[gi]);hb=mode(old,oldbase,rho,'active').read(COMMON,cz)
      qs,leg,xf,_,_=plan442(hb,src['x'],I,cp,cz);pp,_=old442.predict(xf);qo442=qs[int(np.argmax(np.r_[0,pp['learned']]))];notes.update(gi=gi,bid=bid,buy=buy,rawbuy=rawbuy,yoked=public_table(comp,qf,ft),legacy=[qo442,qs[0]],strong_full=wq)
     note('signed',notes)
     def sample(assay,kind):
      note('paired_issue',[kind,t+1,assay.code()]);D,fee,pf=realpair(board,t+1,assay.qi,src['r']);obs=assay.sign(D);note('paired_read',[obs,fee,D,pf]);ct['distinct_pair_bills']+=fee;ct['distinct_pairs']+=1;return obs,fee
     ordinary=sign_normal(h,oq,I,cp,t,get);oz,oc=(sample(q,'own') if comp.valid else (-1,0));gplans=[scompose(tb,gi,oz,oc,comp) if comp.valid else ordinary for gi,tb in enumerate(tabs)]
     if not train:
      fz,fc=(sample(qf,'foreign') if comp.valid else (-1,0));yp=scompose(ft,gi,fz,fc,comp) if comp.valid else ordinary
      ps=[gplans[gi] if buy else ordinary,ordinary,gplans[3] if rawbuy else ordinary,gplans[gi],gplans[3],gplans[1],yp,sign_normal(hb,qo442,I,cp,t,get),sign_normal(hb,qs[0],I,cp,t,get),sign_normal(h,wq,I,cp,t,get)]
     note('nominees',dict(ordinary=[ordinary['v'],ordinary['mask']],conditional=[[v['v'],v['mask']] for v in gplans],arms=None if train else [[v['v'],v['mask']] for v in ps],witness=comp.v))
     # Three separate real confirmers. A deployed route gets only the one issued for its previously nominated challenger.
     full={int(v):get(t+2,fullq(I,int(v))) for v in comp.v}
     per=[]
     for j,pl in enumerate(gplans):per.append(finish(pl,*full[pl['v']],I,cp))
     baseline=finish(ordinary,*full[ordinary['v']],I,cp);field=None if train else np.array([finish(pl,*full[pl['v']],I,cp) for pl in ps]);note('retained',dict(ordinary=baseline,conditional=per,arms=field))
     ycf=[full[int(v)][0]%5 for v in comp.v];mu=[];loss=[]
     for tb in tabs:
      prob=tb['pm'][max(0,oz)].reshape(3,6,5).sum(1);loss.append(float(-np.log(prob[np.arange(3),ycf]).mean()));mu.append([float(tb['pm'][max(0,oz),j]@VAL)*sg(I,v) for j,v in enumerate(comp.v)])
     r=dict(x=X,code=np.r_[q.qi,q.theta,q.cut],ab=comp.ab,risk=comp.risk,valid=comp.valid,hyp=tabs[3]['hyp'],z=oz,extra=oc,common=[cp,cz,h.rho],normalq=oq,table_v=[z['v'] for z in tabs],table_action_gap=[float((z['keep'][0]!=z['keep'][1]).mean()) for z in tabs],O=baseline,variants=per,loss=loss,mu=mu,forecast=tabs[3]['pz'],actual_cf_codes=ycf)
     if not train:r.update(field=field,gate=[buy,rawbuy,bid],partner=[qf.qi,fz,fc],legacyq=qo442)
     vis.append(r)
    streams.append(vis)
   Y=[]
   for b in (0,1):
    j=boards[side^b];ys=[];start,n=(64,32) if train else (128,48)
    for t in range(start,start+n):
     rf,cs=j.obs(t,range(4));ys.append([effect(cs[v]['bit'],rf['bit'],src['g']) for v in range(4)]);note('independent_future',[b,t,j.raw(t)]);ct['future_steps']+=rf['steps']+sum(len(c['sub']) for c in cs.values())
    Y.append(ys)
   row=dict(rt=root,inc=I,ch=ch,y=np.asarray(Y,'i1'),rules=src['r'])
   for ky in streams[0][0]:row[ky]=np.array([[z[ky] for z in vis] for vis in streams])
   rows.append(row);note('end',root)
   if len(rows)%120==0:fp.flush();print(ph,i,len(rows),flush=True)
 d=o/f'data_{i}.npz';assert not d.exists();np.savez_compressed(d,**{k:np.stack([r[k] for r in rows]) for k in rows[0]});out=dict(i=i,n=len(rows),ct=ct,raw=dig(p),sha=dig(d));wr(o/f'exit_{i}.json',out);return out
def run(ph):
 o=H/ph;o.mkdir();(o/'world').mkdir();meta=dict(utc=time.time(),phase=ph,starts=STARTS,windows=WINDOWS,seed=SEED,spec=dig(H/'PROTOCOL.md'),theory=dig(H/'MODEL.md'),bank=dig(H/'bank'/'done.json'),composer=dig(H/'composer443.py'),source=dig(Path(__file__)),cohort=dig(H/'cohort443.py'))
 if ph=='blind':meta.update(fit=dig(H/'fit'/'lock.json'),methods=METHODS)
 wr(o/'start.json',meta)
 with ProcessPoolExecutor(8) as pp:rs=list(pp.map(collect,[(i,ph) for i in range(8)]))
 wr(o/'done.json',dict(utc=time.time(),cases=sum(v['n'] for v in rs),shards=rs));print(enc([v['n'] for v in rs]),flush=True)
if __name__=='__main__':run(sys.argv[1])

