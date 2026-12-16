"""Independent stored trajectory and temporal readout. No simulator or training network import."""
from pathlib import Path
import argparse,gzip,json,hashlib
from collections import defaultdict,Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np
P=Path(__file__).resolve().parent;OLD=P.parent/'prospective_scope_v397'
K=('U','T');A=('usefulness','discovery','random');W=np.r_[np.full(3,1/6),np.full(6,1/12)]
def J(p):return json.loads(p.read_bytes())
def store(p,v):
 with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def U(b,v,g):return -1 if b&~v else int(bool(v&~b&g))
def target(c):
 y=np.array([c[n] for n in ('N','L','R')]);B,C,g=c['B'],c['c'],c['g'];flt=y^C;return np.r_[[U(B,v,g)-U(B,C,g) for v in y],flt&1,flt>>1]
def loss(y,p):return float(W@(np.asarray(y)-p)**2)
def act(p):return int(np.r_[0,p[:3]].argmax())
def program(b,v,p):return (2*b,2*v,2*b+1,2*v+1)[act(p)]
def ctl(r,x):
 if r['cut']==-1:return np.array(r['s'])
 val=x[r['cut']] if r['cut']>=0 else x@r['vec'];return np.array(r['w' if (val-r['mid'])*r['sense']>=0 else 's'])
def paths(d,learn):
 when='ordinary';tr={};rf={};menu={};issued={};seen=[]
 with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
  for ln in f:
   z=json.loads(ln);op=z[0]
   if op=='phase':when=z[1];seen.append(when);continue
   if op=='receipt_menu':_,k,h,v,row=z;assert (k,h,v) not in menu;menu[k,h,v]=(when,row);continue
   if op=='send5':_,n,k,h,root,v,did,o5,a=z;issued[k,n]=(h,root,v,did,o5,a);continue
   _,n,k,h,root,a,y,body,req,exe=z;assert op=='finish' and (k,n) not in tr and exe==[t[2] for t in body[:len(req)]]
   if len(body)>5:
    assert (h,root,req[4],exe[4],body[5][0]+[body[5][1]],req[5])==issued.pop((k,n)) and a==req[5]
   else:assert a==-3
   tr[k,n]=(when,h,root,y,len(body),a,req,body[:6])
 assert not issued and seen==(['sources','witnesses','commit','third','grade'] if learn else ['whole_grade'])
 with gzip.open(d/'references.jsonl.gz','rt',encoding='utf8') as f:
  for ln in f:
   z=json.loads(ln)
   if z[0]=='finished':
    _,n,k,h,rt,tag,p,b,body,req,exe=z;assert tag=='reference' and p==0 and exe==[q[2] for q in body[:len(req)]];rf[k,n]=(h,rt,b,len(body))
 return tr,rf,menu
def regr(xs,ys):
 X=np.array(xs);Y=np.array(ys);mu=X.mean(0);sd=np.sqrt(X.var(0)+.04);v=(X-mu)/sd;return mu,sd,np.linalg.solve(v.T@v+12*np.eye(X.shape[1]),v.T@(Y-Y.mean())),Y.mean()
def one(arg):
 r,i,C,n,partial=arg;b0=r/str(i);M=defaultdict(lambda:defaultdict(Counter));seen={k:set() for k in K};hist={k:{name:([],[]) for name in A[:2]} for k in K};lins={k:{} for k in K};init={k:dict(np.load(OLD/'run1/question_credit'/f'{i}_{k}_next.npz')) for k in K};cost=Counter();ex={};ret={k:'natural' for k in K};selected={}
 def inc(sec,key,**v):M[sec][key].update(v)
 def warm(k,x):
  s=init[k];return (x-s['mu'])/s['sd']@s['w']+s['mean']
 seq=[('practice',z) for z in range(n)]
 if not partial:seq+=[('trial',0)]+[('blind',z) for z in range(C['blind_panels'])]
 for ph,jj in seq:
  d=b0/f'{jj:03}_{ph}';cs=J(d/'cost.json');c=cs['counts'];cost.update(c);stage=cs['stage'];learn=stage=='learn';p0=J(d/'preassigned.json');tr,rf,mnu=paths(d,learn);used=set();urs=set();assert c['episodes']==len(tr)+len(rf) and c['steps']==sum(z[4] for z in tr.values())+sum(z[3] for z in rf.values())
  if learn:
   nat=J(d/'ordinary.json');sks=J(d/'source_and_reserved_recipient.json');srs=J(d/'source_facts.json');qq=J(d/'investigations_before_witness.json');ww=J(d/'witness_facts.json');rs=J(d/'hypotheses_before_recipient.json');nom=J(d/'third_predictions_and_issued_programs.json');ends=J(d/'third_executions.json');answer=J(d/'third_measured_and_next_learning.json')
  else:full=J(d/'whole_grade.json');ee=J(d/'whole_issued_executions.json')
  for k in K:
   assert p0[k]['ret']==ret[k];q=dict(np.load(d/(k+'_public_model.npz')));root=q['root'];b=q['b'];g=q['g'];assert not seen[k].intersection(root);seen[k].update(root);N=len(b)
   def ref(h,rid):
    entry=rf[k,rid];urs.add((k,rid));assert entry[:2]==(h,root[h]);return entry
   def read(h,u,idd):
    idx=idd['id'] if isinstance(idd,dict) else idd;row=tr[k,idx];used.add((k,idx));_,hh,rt,y,ns,late,req,t=row;v,mode=(u//2,u%2) if u<8 else (u-8,2);phs,obs=mnu[k,h,v];assert (hh,rt)==(h,root[h]) and obs['root']==rt and obs['submitted']==v and q['legal'][h,v] and (len(req)<=4 or req[4]==v)
    assert late==obs[['nat','resp','old'][mode]]
    if len(t)>5:assert obs['did']==t[4][2] and obs['o5']==t[5][0]+[t[5][1]] and obs['o4']==t[4][0]+[t[4][1]]
    if isinstance(idd,dict):assert y==idd['bit'] and ns==idd['steps']
    return row
   def quartet(h,v,c0,site):
    assert (c0['h'],c0['root'],c0['g'],c0['b'],c0['v'])==(h,root[h],g[h],b[h],v);ref0=ref(h,c0['ref']);assert c0['B']==ref0[2];orders=[2*b[h],2*v,2*b[h]+1,2*v+1];raw=[read(h,y,id0) for y,id0 in zip(orders,c0['ids'])];assert [z[3] for z in raw]==[c0[n] for n in ('c','N','L','R')] and sum(v[4] for v in raw)+ref0[3]==c0['steps']
    if site=='source':assert raw[0][0]=='ordinary' and raw[1][0]=='sources'
    if site=='witness':assert all(r0[0]=='witnesses' for r0 in raw)
    if site=='recipient':assert all(r0[0] in ('third','grade') for r0 in raw)
    assert raw[0][7][:4]==raw[1][7][:4] and raw[0][7][:5]==raw[2][7][:5] and raw[1][7][:5]==raw[3][7][:5];return target(c0)
   if learn:
    sp=p0[k]['held'];S,W0,T,H=[set(sp[n]) for n in ('s','w','t','serve')];assert len(S)+len(W0)+len(T)+len(H)==len(S|W0|T|H)==N;oo=nat[k];observ={}
    for h,ob in oo['ordinary'].items():
     h=int(h);v=read(h,2*b[h],ob);assert v[0]=='ordinary';observ[h]=v[3]
    assert set(observ)==S
    for row in oo['service']:
     h=row['h'];raw0=read(h,p0[k]['service'][h],row['res']);B=ref(h,row['B']['id']);assert h in H and raw0[0]=='ordinary' and B[2]==row['B']['bit'];inc('service',k,n=1,utility=U(B[2],raw0[3],g[h]),target_met=int(bool(raw0[3]&g[h])))
    cb=Counter();size=dict((n,len(hist[k][n][1])) for n in A[:2]);total=len(sp['tickets']);assert all(len(z)==total for z in [sks[k],ww[k],srs[k],answer[k]['actual'],ends[k]]);inc('exposure',k,waves=1,tickets=total,without_match=C['tickets']-total)
    for p,tk,s0,a,w0,rc,alt,pred,commands,actual,ans,credit in zip(sks[k],sp['tickets'],srs[k],qq[k],ww[k],rs['main'][k],rs['comparisons'][k],nom['pred'][k],nom['commands'][k],ends[k],answer[k]['actual'],answer[k]['feedback']):
     h,v,ws,t=p['h'],p['v'],p['ws'],p['target'];grp=int(b[h])*16+4*v+int(g[h]);assert h in S and set(ws)<=W0 and t in T and src_match(tk,p) and all((b[j],g[j],q['legal'][j,v])==(b[h],g[h],True) for j in [t]+ws);assert p['why']!='failure' or not (observ[h]&g[h]);assert p['why']!='routine' or src_match(dict(opts=[tk['opts'][tk['scheduled']]]),p)
     sy=quartet(h,v,s0,'source');assert s0['c']==observ[h];ty=quartet(t,v,ans,'recipient');base=q['base'][t,v];xs=q['x'][h,v];xt=q['x'][t,v];es=sy-q['base'][h,v];truth=np.r_[0,ty[:3]];memo={};assert a['fit_sizes']==size and a['pool']==ws and a['root']==root[h]
     for name,wh in a['chosen'].items():
      wy=quartet(wh,v,w0[name],'witness');memo[name]=wy;fx=np.array(a['features']);rd=min(int(len(ws)*tk['rnd']),len(ws)-1)
      if name in A[:2]:
       val=warm(k,fx) if name=='discovery' else np.zeros(len(fx))
       if name in lins[k]:
        m,sd,co,av=lins[k][name];val+=((fx-m)/sd@co+av)
       assert np.allclose(val,a['scores'][name],atol=1e-6);ii=rd if tk['explore']<.25 or not np.ptp(val)>1e-12 else val.argmax()
      else:ii=rd
      assert wh==ws[ii];cb[k+'/'+name+'/steps']+=s0['steps']+w0[name]['steps']+ans['steps'];cb[k+'/'+name+'/tickets']+=1
     for name,rp in {**rc,**alt}.items():
      wh=a['chosen'].get(name,a['chosen']['usefulness']);xw=q['x'][wh,v];wy=memo.get(name,memo['usefulness']);ew=wy-q['base'][wh,v];e0,e1=es,ew
      if name=='swapped':e0,e1=wy-q['base'][h,v],sy-q['base'][wh,v]
      if name=='geometry':e1=np.zeros(9)
      kd=rp['kind'];sc,wc=map(np.asarray,[rp['s'],rp['w']]);aa=rp['alpha'];assert rp['group']==grp and all(0<=a0<=1 for a0 in aa) and rp['merit']>=0
      if kd=='source':assert np.allclose(sc,e0*aa[0],atol=1e-6) and np.array_equal(sc,wc)
      elif kd=='pooled':assert np.allclose(sc,(e0+e1)*(.5*aa[0]),atol=1e-6) and np.array_equal(sc,wc)
      elif kd=='base':assert np.max(abs(sc))+np.max(abs(wc))==0
      else:
       assert np.allclose(sc,e0*aa[0],atol=1e-6) and np.allclose(wc,e1*aa[1],atol=1e-6);sval=xs[rp['cut']] if kd=='axis' else xs@rp['vec'];wval=xw[rp['cut']] if kd=='axis' else xw@rp['vec'];assert (wval-sval)*rp['sense']>0 and np.isclose(.5*(sval+wval),rp['mid'],atol=3e-5)
      assert np.allclose(pred[name],base+ctl(rp,xt),atol=1e-6)
     for name,pr in pred.items():
      xp=program(b[t],v,pr);assert xp==commands[name];r1=read(t,xp,actual[name]);assert r1[0]=='third' and r1[3]==ans[['c','N','L','R'][act(pr)]];u=truth[act(pr)];inc('third',k+'/'+name,n=1,net=int(u),help=int(u>0),harm=int(u<0),possible=int(truth.max()>0),regret=float(truth.max()-u),factual_loss=loss(ty,pr),utility_mse=float(np.square(ty[:3]-pr[:3]).mean()),bit_mse=float(np.square(ty[3:]-pr[3:]).mean()))
     assert np.allclose(pred['repeat_source'],sy) and np.allclose(pred['repeat_witness'],memo['usefulness']);groups=['all',p['why'],'prior_target_met' if ans['c']&g[t] else 'prior_target_missed']
     for role in A:
      wy=memo[role];fals=np.r_[0,wy[:3]].max()>np.r_[0,wy[:3]][act(sy)];v0=loss(ty,pred['source'])-loss(ty,pred[role]);cr=np.array(pred[role])-base;paid=credit[role];assert int(fals)==paid['falsified'] and np.isclose(v0,paid['benefit'],atol=1e-6) and np.isclose(paid['energy'],sum(W*cr**2),atol=1e-6) and np.isclose(paid['agreement'],sum(W*cr*(ty-base)),atol=1e-6)
      inc('inquiry',k+'/'+role,n=1,multiple=int(len(ws)>1),investigated_failure=int(p['why']=='failure'),different_from_rand=int(a['chosen'][role]!=a['chosen']['random']),strict_counterexample=int(fals),source_positive=int(sy[:3].max()>0),counterexample_to_positive=int(fals and sy[:3].max()>0),factual_gain=v0,**{rc[role]['kind']:1})
      if role in A[:2]:
       x=np.array(a['features'][ws.index(a['chosen'][role])]);hist[k][role][0].append(x);hist[k][role][1].append(v0 if role=='usefulness' else float(fals)-warm(k,x))
      for cnam in (['source','base','pooled','geometry','swapped','discovery','random','repeat_source'] if role=='usefulness' else ['source','base']):
       n1,n0=act(pred[role]),act(pred[cnam]);df=truth[n1]-truth[n0];dl=loss(ty,pred[cnam])-loss(ty,pred[role]);labs=groups+(['contradiction'] if fals else ['compatible'])
       for lab in labs:inc('paired',k+'/'+role+':'+cnam+'/'+lab,n=1,changed=int(n1!=n0),help=int(df>0),harm=int(df<0),net=int(df),predict_gain=dl)
       if role=='usefulness' and cnam in ('geometry','source') and fals and df:
        tag=k+'/'+cnam+('/help' if df>0 else '/harm')
        if tag not in ex:
         ru=rc[role];ex[tag]=dict(source=i,wave=jj,roots=[s0['root'],w0[role]['root'],ans['root']],programs=[int(b[h]),v],source_effect=sy[:3].tolist(),witness_effect=wy[:3].tolist(),before=pred[cnam][:3],updated=pred[role][:3],kind=ru['kind'],cut=ru['cut'],mid=ru['mid'],alpha=ru['alpha'],third=ty[:3].tolist(),change=int(df))
    for s,(xs,ys) in hist[k].items():
     if ys:lins[k][s]=regr(xs,ys)
    for role in A:
     for qkey in ('steps','tickets'):
      key=k+'/'+role+'/'+qkey;assert cb[key]==c.get(key,0)
   else:
    rr=full[k];codes=p0[k]['commands'];sums=Counter()
    for h,(o,ac) in enumerate(zip(rr['rows'],ee[k])):
     B=ref(h,o['B']['id']);assert B[2]==o['B']['bit'] and o['root']==root[h];y={}
     for name,a0 in codes.items():
      n1=read(h,a0[h],ac[name]);assert n1[0]=='ordinary';y[name]=U(B[2],n1[3],int(g[h]))
     assert y==o['score'];sums.update(y)
     if ph in ('trial','blind'):
      raw={int(s):read(h,int(s),x) for s,x in o['legit'].items()};leg=[(2*int(v)+s0) for v in (np.flatnonzero(q['legal'][h]) if q['reach'][h] else [b[h]]) for s0 in (0,1)];assert set(raw)==set(leg);assert all(v[0] in ('ordinary','whole_grade') for v in raw.values());n0=y['natural'];mx=max(U(B[2],raw[z0][3],int(g[h])) for z0 in leg)
      for nm,yy in y.items():
       z=yy-n0;inc(ph,k+'/'+nm,n=1,net=z,help=int(z>0),harm=int(z<0),rel_old=yy-y['old_constant'],possible=int(mx>n0),attained=int(mx>n0 and mx==yy));met=bool(ac['natural']['bit']&g[h]);inc(ph+'_by_original',k+'/'+nm+('/met' if met else '/miss'),n=1,net=z)
    assert sums==rr['tot'] and rr['before']==ret[k]
    if ph!='blind':
     m=['retained','natural','old_constant','old_neural','original','fixed_live','ordinary',*A,'unverified'];chosen=max(m,key=sums.get);assert chosen==rr['option'];key=rr['after'];inc('admissions',k+'/'+stage,**{chosen:1})
     if ph=='trial':selected[k]=key
     else:ret[k]=key
    else:assert not rr['option'] and p0[k]['selected']==selected[k]
  assert used==set(tr) and urs==set(rf)
 return dict(id=i,metrics=dict(M),cost=cost,examples=ex)
def src_match(t,p):return any(all(p[z]==a[z] for z in ('h','v','ws','target')) for a in t['opts'])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--run',default='run1');ap.add_argument('--first',type=int);ap.add_argument('--out',default='readout');a=ap.parse_args();r=P/a.run;C=J(r/'start.json')['cfg'];n=a.first if a.first else J(r/'exit.json')['waves'];partial=a.first is not None
 if not partial:assert J(r/'exit.json')['complete']
 dst=r/a.out;dst.mkdir();stats=defaultdict(lambda:defaultdict(Counter));cost=Counter();ex={}
 with ProcessPoolExecutor(max_workers=min(6,len(C['sources']))) as pool:
  for ans in pool.map(one,[(r,i,C,n,partial) for i in C['sources']]):
   store(dst/(str(ans['id'])+'.json'),ans);cost.update(ans['cost'])
   for s,ms in ans['metrics'].items():
    for k,t in ms.items():stats[s][k].update(t)
   for nm,o in ans['examples'].items():ex.setdefault(nm,o)
 if not partial:
  cs=Counter()
  for st,t in J(r/'exit.json')['cost'].items():cs.update(t)
  assert cs==cost
 store(dst/'all.json',dict(partial=partial,waves=n,metrics=dict(stats),cost=cost,examples=ex))
if __name__=='__main__':main()
