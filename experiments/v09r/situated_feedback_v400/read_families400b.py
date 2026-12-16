"""Replay only stored public frames, issued experiments, physical receipts and commitments. Never start an environment."""
from pathlib import Path
import json,gzip,argparse
from collections import Counter,defaultdict
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from policy400 import state,prep,design,LIVE
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def put(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=lambda v:v.tolist())
def utility(ref,val,g):return -1 if ref&~val else int(bool(val&~ref&g))
def update(w,H,q,o,T):
 x=w*T[H[:,q]+2,o+2];return x/x.sum()
def adjusted(v,ob,tau):
 n=np.full(len(v),tau,dtype=float);y=np.array(v)*tau
 for q,o in ob:n[q]+=1;y[q]+=o
 return y/n
def nextq(w,H,T,old):
 mean=np.r_[0,w@H];rank={}
 for q in range(H.shape[1]):
  if q in old:continue
  post=[];p=w@T[H[:,q]+2]
  for o in range(-2,3):post.append(np.r_[0,update(w,H,q,o,T)@H])
  z=np.asarray(post);rank[q]=(round(float(p@z.max(1)-max(mean)),10),round(float(p@((z-mean)**2).sum(1)),10))
 return max(rank,key=rank.get)
def arr(a,b):assert np.allclose(a,b,rtol=1e-10,atol=1e-10),(a,b)
def one(args):
 i,r,C=args;s=r/str(i);M=defaultdict(Counter);ex={};rows=[];cost=Counter();rules=j(P/'library1/rules.json');tables={e:dict(np.load(P/'library1'/f'early_{e}.npz')) for e in range(4)};seen={'U':set(),'T':set()};cal={k:[np.ones((5,5))+.8*np.eye(5),np.zeros(5),0] for k in seen};taus=np.array([.25,1.,4.,16.,1e12]);meta=j(P/'library1/sources.json');old={z[3] for f in ['discovery','valuation'] for z in meta[f]}
 for ph,sz in [('practice',C['practice_panels']),('blind',C['blind_panels'])]:
  for pan in range(sz):
   d=s/f'{pan:03}_{ph}';cc=Counter(j(d/'cost.json')['counts']);cost.update(cc);ct=Counter()
   with gzip.open(d/'family_paths.jsonl.gz','rt',encoding='utf8') as f:log=[json.loads(v) for v in f]
   with np.load(d/'public_before.npz') as bank:
    for k in seen:
     def inc(group,**vals):M[ph+'/'+k+'/'+group].update(vals)
     def public(h,field):return bank[k+'_'+field][h]
     fam=j(d/(k+'_families.json'));data=j(d/(k+'_all.json'));roots=fam['roots'];pairs=fam['pairs'];assert not set(roots)&(seen[k]|old);seen[k].update(roots);bb=fam['b'];gg=fam['g'];legal=np.asarray(fam['legal'],bool);T=np.asarray(fam['transition']);tau=float(fam['tau']);counts,errors,ncal=cal[k];arr(T,counts/counts.sum(1)[:,None]);assert ncal==fam['prior_calibrations'] and tau==(taus[errors.argmin()] if ncal else 1)
     R={};sig={};bykey={};Q={};NR={};keep={};seal={};issu={};menu={};used=set();len0={};thepair=dict(pairs)
     assert len({h for pair in pairs for h in pair})==2*len(pairs)
     for ix,v in enumerate(log):
      kk,stage,tag,*t=v
      if kk!=k:continue
      if tag=='tape_registered':
       h,rt,tape,sha=t;assert roots[h]==rt and (h,tape) not in sig;sig[h,tape]=sha
      elif tag=='issue':
       h,rt,tape,pid,tm,obs,a=t;assert roots[h]==rt and (h,tape,pid) not in issu;issu[h,tape,pid]=(ix,tm,obs,a)
      elif tag=='finished':
       sid,h,rt,tape,pid,e,dc,y,tr,req=t;key=h,tape,pid;assert sid not in R and key not in bykey and roots[h]==rt and len(tr)==len(req) and 0<=y<=3 and (h,tape) in sig;assert [l[0]+[l[1]] for l in tr[:4]]==public(h,'O').tolist() and req[:3]==public(h,'Q').tolist() and [l[2] for l in tr[:3]]==public(h,'A').tolist()
       if pid==-2:
        assert req[3]==(public(h,'ab')[0] if public(h,'ab')[0]>=0 else tr[3][1]) and all(req[t0]==tr[t0][1] for t0 in range(4,len(tr)))
       else:
        assert req[3]==public(h,'q3') and tr[3][2]==public(h,'e3') and tr[4][0]+[tr[4][1]]==public(h,'o4').tolist() and req[4]==e and legal[h,e] and e==(bb[h] if pid==-1 else rules[pid]['e']);first=None
        if pid>=0:
         rule=rules[pid];x=prep(public(h,'x'),bb[h],gg[h],legal[h])
         if rule['a']>=0:
          for t0 in range(5,len(tr)):
           st=state(tr[t0][0]+[tr[t0][1]],tr[t0-1][2],tr[4][2],req[t0-1],np.asarray(tr[4][0]));z=design(x,e,t0,st,np.zeros(LIVE,'f'),1)
           if all((z[col]<=cut if left else z[col]>cut) for col,cut,left in rule['when']):first=[t0,rule['a']];break
        assert first==dc and all(req[t0]==(dc[1] if dc and dc[0]==t0 else tr[t0][1]) for t0 in range(5,len(tr)))
       if dc:
        ii,tm,oo,aa=issu.pop(key);assert ii<ix and [tm,aa]==dc and oo==tr[tm][0]+[tr[tm][1]]
       assert (stage=='investigation' and tape<3) or (stage=='future' and tape>=3 and h in seal and seal[h][0]<ix);R[sid]=(ix,h,tape,pid,y,len(tr),dc);bykey[key]=sid;ct.update(paths=1,reference=int(pid==-2),steps=len(tr))
       if pid==-1:len0[h,tape]=repr(tr)
      elif tag=='menu':
       h,hf,ids,mu,hi,rand=t;assert stage=='design' and thepair[h]==hf;menu[h]=(ix,ids,mu,hi,rand)
      elif tag=='question':
       role,h,wh,num,q,pid,oldq=t;assert stage=='investigation' and menu[h][0]<ix;Q[h,role,num]=(ix,wh,q,pid,oldq)
      elif tag=='nominate_whole':
       role,h,wh,nom,pid,bef,pr=t;assert stage=='investigation';NR[h,role]=(ix,wh,nom,pid,bef,pr)
      elif tag=='retain':
       role,h,nom,fin,dy,pval=t;assert stage=='investigation' and NR[h,role][0]<ix;keep[h,role]=(ix,nom,fin,dy,pval)
      elif tag=='locked_before_futures':
       h,lock=t;assert stage=='sealed' and h not in seal;seal[h]=(ix,lock)
      else:raise ValueError(tag)
     assert not issu and len(menu)==len(data)==len(seal)==len(pairs)
     def delta(h,t,pid,receipt,before):
      sid=[bykey[h,t,p] for p in [-2,-1,pid]];assert sid==[receipt[n] for n in ('ref','base','action')];rs=[R[n] for n in sid];assert all(z[0]<before for z in rs);used.update(sid);dy=utility(rs[0][4],rs[2][4],gg[h])-utility(rs[0][4],rs[1][4],gg[h]);steps=sum(z[5] for z in rs);assert (dy,steps)==(receipt['delta'],receipt['steps']);return dy
     for case in data:
      h=case['h'];hf=case['foreign'];ids=case['ids'];e=case['early'];H=np.asarray(case['matrix']);w=np.array(case['weights']);m=np.asarray(case['prior']);db=tables[e];cols=[list(db['i']).index(pid) for pid in ids];assert np.array_equal(H,db['Y'][:,cols]) and case['indices']==db['root'].tolist() and case['hist_sources']==db['src'].tolist() and legal[h,e] and legal[hf,e] and gg[h]==gg[hf] and bb[h]==bb[hf]
      x=prep(public(h,'x'),bb[h],gg[h],legal[h]);dist=np.mean(((db['x']-x)/(db['x'].std(0)+.3))**2,1);w1=np.exp(-2*(dist-dist.min()));arr(w,w1/w1.sum());arr(m,w@H);nmenu,pi,mu,oldh,rand=menu[h];arr(m,mu);assert ids==pi and oldh==case['hist_choice']==(int(m.argmax()) if max(m)>1e-10 else -1);L,locked=seal[h];assert locked==case['locked'];pr=case['experiment'];assert set(pr)=={'adaptive','fixed','foreign','fixed_foreign','foreign_then_local','random','confirm_only'};assert locked['history']==oldh and locked['native']==-1
      for name,v in pr.items():
       local=hf if name in ('fixed_foreign','foreign','foreign_then_local') else h;confirm_h=hf if name in ('fixed_foreign','foreign') else h;pp=w.copy();asked=[];ob=[]
       assert v['where']==local and v['confirm_where']==confirm_h
       for t0 in range(2):
        qi,wh,q,pid,oldq=Q[h,name,t0];assert wh==local and ids[q]==pid and oldq==asked and qi>nmenu;nextix=Q[h,name,1][0] if t0==0 else NR[h,name][0];assert qi<nextix
        expect=rand[t0] if name=='random' else nextq(w if name in ('fixed','fixed_foreign','confirm_only') else pp,H,T,asked);assert q==expect==v['questions'][t0];val=delta(local,t0,pid,v['raw'][t0],nextix);assert v['obs'][t0]==[q,val];asked.append(q)
        if name!='confirm_only':pp=update(pp,H,q,val,T);ob.append((q,val))
       pn=adjusted(pp@H,ob,tau);arr(v['pred_hist'],pp@H);arr(v['pred'],pn);nom=int(pn.argmax());ni,wh,no,pid,bef,prob=NR[h,name];arr(pn,prob);assert (wh,no,pid,bef)==(confirm_h,nom,ids[nom],nom if pn[nom]>1e-10 else -1);ki,n2,fin,val0,p1=keep[h,name];assert ni<ki<L;dy=delta(confirm_h,2,ids[nom],v['confirm'],ki);post=adjusted(update(pp,H,nom,dy,T)@H,ob+[(nom,dy)],tau);arr(post,v['post']);arr(post[nom],p1);assert dy==val0 and n2==nom and fin==(nom if post[nom]>1e-10 else -1)==v['final']==locked[name] and locked[name+'_before_confirm']==bef and locked[name+'_force_nom']==nom
       assert v['logical_steps']==sum(y['steps'] for y in [*v['raw'],v['confirm']]);inc('investigate/'+name,cases=1,logical_episodes=9,logical_steps=v['logical_steps'],changed_from_history=int(fin!=oldh),nom_changed=int(nom!=int(m.argmax())),question_reordered=int(asked!=pr['fixed']['questions']),changed_at_confirmation=int(fin!=bef),retained=int(fin>=0),q_nonzero=sum(int(vv['delta']!=0) for vv in v['raw']),confirmation_nonzero=int(dy!=0))
      assert pr['fixed']['questions']==pr['fixed_foreign']['questions'] and pr['foreign']['questions']==pr['foreign_then_local']['questions'] and locked['copy_confirmation']==(pr['adaptive']['nom'] if pr['adaptive']['confirm']['delta']>0 else -1)
      Y=np.array(case['ground']);n=Y.shape[0];assert Y.shape==(C['held_tapes'] if ph=='blind' else min(4,C['held_tapes']),len(ids));assert len(set(sig[h,t] for t in range(3,3+n)))==n
      for t0,recv in enumerate(case['receipts']):
       for q,rc in enumerate(recv):assert Y[t0,q]==delta(h,3+t0,ids[q],rc,float('inf'))
      if ph=='practice':
       for q in range(Y.shape[1]):
        for t0 in range(n-1):counts[Y[t0,q]+2,Y[t0+1,q]+2]+=1
       for zt,ta in enumerate(taus):
        for nm in ('adaptive','fixed','random'):
         v=pr[nm];errors[zt]+=np.square(adjusted(v['pred_hist'],v['obs'],ta)-Y.mean(0)).sum()
       cal[k][2]+=3
      outcomes={nm:(np.zeros(n,int) if q<0 else Y[:,q]) for nm,q in locked.items()};best=Y.mean(0);optimal=max(0,max(best));inc('context',families=1,tapes=n,hist_positive=int(oldh>=0),useful_family=int(optimal>0),useful_any_shock=int(Y.max()>0),positive_net_utility=optimal,mixed_sign_rules=int(((Y.max(0)>0)&(Y.min(0)<0)).sum()),changing_rules=int((np.ptp(Y,axis=0)>0).sum()),varied_states=int(len({len0[h,t] for t in range(3,3+n)})>1),rules=len(ids))
      def score(gr,y):
       s0=int(y.sum());inc(gr,families=1,tapes=n,credits=s0,positive_tapes=int((y>0).sum()),negative_tapes=int((y<0).sum()),positive_families=int(s0>0),negative_families=int(s0<0))
      for nm,y in outcomes.items():score('arm/'+nm,y)
      for a,b in [('adaptive','history'),('adaptive','fixed'),('fixed','fixed_foreign'),('adaptive','foreign'),('adaptive','random'),('adaptive','confirm_only'),('adaptive','copy_confirmation'),('foreign_then_local','foreign'),('adaptive','adaptive_before_confirm'),('adaptive','adaptive_force_nom'),('confirm_only','history')]:
       y=outcomes[a]-outcomes[b];score('paired/'+a+':'+b,y);key=k+'/'+a+':'+b+('/help' if sum(y)>0 else '/harm')
       if ph=='blind' and sum(y)!=0 and key not in ex:
        ex[key]=dict(source=i,panel=pan,receiver=roots[h],foreign=roots[hf],rules=ids,history_prediction=m,questions=pr['adaptive']['obs'],confirmation=pr['adaptive']['confirm']['delta'],selected_local_slots=[locked[a],locked[b]],future_delta_1=outcomes[a],future_delta_2=outcomes[b])
      rows.append(dict(ph=ph,source=i,panel=pan,k=k,h=h,root=roots[h],other=roots[hf],ids=ids,ground=Y,initial=m,decisions=locked,adaptive_q=pr['adaptive']['obs'],confirm=pr['adaptive']['confirm']['delta'],tau=tau))
     assert used==set(R)
   assert all(ct[n]==cc[n] for n in ['paths','reference','steps'])
 last=j(s/'end.json');assert cost==last['cost']
 for k,(mat,er,n) in cal.items():arr(mat,last['kernels'][k]['counts']);arr(er,last['kernels'][k]['errors']);assert n==last['kernels'][k]['n']
 return dict(i=i,metrics=dict(M),examples=ex,cost=cost,rows=rows)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);r=P/ap.parse_args().run;cfg=j(r/'start.json')['cfg'];assert j(r/'exit.json')['complete'];d=r/'readout2';d.mkdir();cc=Counter();MM=defaultdict(Counter);EE={};n=0;x=0
 with ProcessPoolExecutor(max_workers=min(4,len(cfg['sources']))) as pool:
  for rec in pool.map(one,[(i,r,cfg) for i in cfg['sources']]):
   with gzip.open(d/(str(rec['i'])+'_families.jsonl.gz'),'xt',encoding='utf8',compresslevel=1) as f:
    for v in rec.pop('rows'):f.write(json.dumps(v,separators=(',',':'),default=lambda t:t.tolist())+'\n');x+=1
   cc.update(rec['cost']);n+=1
   for k,v in rec['metrics'].items():MM[k].update(v)
   for k,v in rec['examples'].items():EE.setdefault(k,v)
   put(d/(str(rec['i'])+'.json'),rec)
 put(d/'all.json',dict(metrics=dict(MM),examples=EE,cost=cc,sources=n));print(n,x,dict(cc))
if __name__=='__main__':main()

