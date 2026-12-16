"""Read paid executions, pre-outcome proposals and complete admission decisions. No simulator access in this measurement."""
from pathlib import Path
import json,gzip
from collections import Counter,defaultdict
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import argparse
ROOT=Path(__file__).resolve().parent
def js(f):return json.loads(f.read_bytes())
def put(f,x):
 with f.open('x',encoding='utf8') as z:json.dump(x,z,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def zarr(p):
 with np.load(p) as f:return dict(f)
def u(B,z,g):return -1 if B&~z else int(bool(z&~B&g))
def d3(B,c,ys,g):return np.array([u(B,y,g)-u(B,c,g) for y in ys])
def xt(table,h,b,v):return np.array([table[h,v,0],table[h,b,1],table[h,v,1]])
def program(y):return int(np.asarray([0,*y]).argmax())
ARMS=('inquire','yoked','practice');K=('U','T')
def case_choice(val,b,legal,reach):
 v=np.where(legal[:,:,None],val,-np.inf).reshape(len(b),8);ii=np.arange(len(b));a=v.argmax(1);n=2*b;return np.where(~reach|(v[ii,n]>=v[ii,a]),n,a).astype(int)
def physical(d):
 pp={};rc={};ref={};bound={};stage=0;when={};menus={};sent={}
 with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
  for line in f:
   z=json.loads(line);t=z[0]
   if t in ('sources_issued','witnesses_issued'):
    assert t not in bound;stage+=1;bound[t]=z[1];continue
   if t=='receipt_menu':
    _,k,h,v,o=z;menus[k,h,v]=o;when[k,h,v]=stage;continue
   if t=='send5':
    _,n,k,h,root,early,did,o5,a=z;sent[k,n]=(h,root,early,did,o5,a);continue
   assert t=='finish';_,n,k,h,r,a,y,tr,asked,did=z;assert (k,n) not in pp and did==[s[2] for s in tr[:len(did)]]
   if len(tr)>5:
    x,root,early,ex,o5,b=sent.pop((k,n));assert (x,root,b)==(h,r,a) and early==asked[4] and ex==did[4] and asked[5]==a and o5==tr[5][0]+[tr[5][1]]
   else:assert a==-3
   pp[k,n]=(h,r,y,len(tr),asked,a,tr[:6]);rc[k,n]=stage
 assert not sent
 with gzip.open(d/'references.jsonl.gz','rt',encoding='utf8') as f:
  for line in f:
   z=json.loads(line)
   if z[0]=='finished':
    _,n,k,h,r,tag,slot,b,tr,sub,ex=z;assert tag=='reference' and slot==0 and ex==[q[2] for q in tr[:len(sub)]];ref[k,n]=h,r,b,len(tr)
 return pp,rc,ref,bound,menus,when
def one(arg):
 root,i,C,ww=arg;base=root/str(i);M=defaultdict(lambda:defaultdict(Counter));cost=Counter();ex={};ret={k+'/'+role:'natural' for k in K for role in ARMS};seen={k:set() for k in K};end=js(base/'frozen_before_blind.json')
 def inc(g,key,**x):M[g][key].update(x)
 for ph,j in [('practice',j) for j in range(ww)]+[('trial',0)]+[('blind',j) for j in range(C['blind_panels'])]:
  d=base/f'{j:03}_{ph}';co0=js(d/'cost.json');co=co0['counts'];cost.update(co);plans=js(d/'plans_before_outcomes.json');stage=plans['stage'];assert stage==co0['stage'] and plans['ret']==ret and (ph!='blind' or plans['selection']==end);PP,rc,REF,bound,menu,when=physical(d);assert len(PP)==co['acting'] and len(REF)==co['reference'] and len(PP)+len(REF)==co['episodes'] and sum(v[3] for v in PP.values())+sum(v[3] for v in REF.values())==co['steps'];used=set();refer=set()
  if stage=='learn':
   ods=js(d/'ordinary.json');source=js(d/'sources_before_intervention.json');before=js(d/'witness_chosen_before_its_outcome.json');sc=js(d/'source_actual_facts.json');wc=js(d/'witness_actual_and_update.json')
  else:
   keep=js(d/'whole_trial_decision.json');actual=js(d/'physically_played_programs.json')
  for k in K:
   q=zarr(d/(k+'_before.npz'));z=q['roots'];b=q['b'];g=q['goal'];assert not seen[k].intersection(z);seen[k].update(z)
   def native(h,v,s,id0):
    y=PP[k,id0];used.add((k,id0));o=menu[k,h,v];asked=o[('nat','resp','old')[s]];assert y[0]==h and y[1]==z[h]==o['root'] and (len(y[4])<=4 or y[4][4]==v) and y[5]==asked
    if y[3]>5:assert y[6][4][0]+[y[6][4][1]]==o['o4'] and y[6][5][0]+[y[6][5][1]]==o['o5'] and y[6][4][2]==o['did']
    return y
   def reff(h,rid):
    f=REF[k,rid];refer.add((k,rid));assert f[:2]==(h,z[h]);return f
   def decode(a):return (a//2,a%2) if a<8 else (a-8,2)
   def verify(h,v,c,minstage):
    assert c['h']==h and c['root']==z[h] and c['b']==b[h] and c['v']==v and c['g']==g[h];p=reff(h,c['ref']);assert c['B']==p[2];ss=[native(h,aa,s,num) for (aa,s),num in zip(((b[h],0),(v,0),(b[h],1),(v,1)),c['ids'])]
    assert [s[2] for s in ss]==[c[x] for x in ('c','N','L','R')] and sum(s[3] for s in ss)+p[3]==c['steps'];assert ss[0][6][:4]==ss[1][6][:4] and ss[0][6][4][:2]==ss[1][6][4][:2];assert ss[0][6][:5]==ss[2][6][:5] and ss[1][6][:5]==ss[3][6][:5]
    if minstage==2:assert all(rc[k,n]==2 for n in c['ids']) and all(when[k,h,aa]==2 for aa in (b[h],v))
    else:assert rc[k,c['ids'][0]]==0 and rc[k,c['ids'][1]]==1 and when[k,h,v]==1
    return d3(c['B'],c['c'],[c[x] for x in ('N','L','R')],c['g'])
   for role in ARMS:
    y0=q[role+'/base'];t=q[role+'/condition'];pop=q['passive'];cur=q[role+'/working'];assert np.allclose(y0,np.einsum('nacz,nc->naz',t,pop),atol=2e-6);pr=np.einsum('nacz,nac->naz',t,q[role+'/bought'])
    for mode,v in [('candidate',cur),('no_message',y0),('purchase_mix',pr+cur-y0),('global',q[role+'/global_value']),('direct',q[role+'/direct_value'])]:
     a0=case_choice(v,b,q['legal'],q['reach']);a1=q[role+'/'+mode];ix=np.flatnonzero(a0!=a1)
     if len(ix):
      # stored forecast quantities are float32; only an actual numerical tie can move the native float64 argmax.
      vv=v.reshape(len(b),8);assert max(abs(vv[ix,a1[ix]]-vv[ix,a0[ix]]))<1e-6
   if stage=='learn':
    split=plans['split'][k];src=set(split['src']);witness=set(split['witness']);srv=set(split['service']);assert len(src|witness|srv)==len(z) and not src&witness and not srv&(src|witness);org={x['h']:x for x in ods['default'][k]};assert set(org)==src
    for h,row in org.items():n=native(h,b[h],0,row['id']);assert row['bit']==n[2] and rc[k,row['id']]==0
    for row in ods['service'][k]:
     h=row['h'];f=reff(h,row['B']['id']);assert h in srv and f[2]==row['B']['bit']
     for role,val in row['served'].items():
      v,s=decode(q[role+'/retained'][h]);ny=native(h,v,s,val['id']);assert ny[2]==val['bit'] and rc[k,val['id']]==0;inc('service',k+'/'+role,n=1,fail=int(not (val['bit']&g[h])),utility=u(f[2],val['bit'],int(g[h])))
    assert bound['sources_issued'][k]==[[t['h'],t['v']] for t in source[k]['inquire']]
    for role in ARMS:
     key=k+'/'+role;ss=source[k][role];asks=before[k][role];tags=sc[k][role];complete=wc['receipts'][k][role];nb=len(ss);assert nb==len(split['design'])==len(asks)==len(tags)==len(complete)==co.get(key+'/pairs',0);assert wc['training'][k][role]['after']-wc['training'][k][role]['before']==2*nb and bound['witnesses_issued'][k][role]==[[t['chosen'],t['v']] for t in asks];st=0
     for ticket,(src0,decision,cs,an) in enumerate(zip(ss,asks,tags,complete)):
      h,v,wt=src0['h'],src0['v'],src0['witness'];h2=decision['chosen'];ac=an['actual'];assert h in src and set(wt)<=witness and h2 in wt and not h in wt and h2!=h and b[h]==b[h2] and g[h]==g[h2] and b[h]!=v and q['legal'][h,v] and q['legal'][h2,v];assert org[h]['bit']==src0['c']==cs['c'] and (src0['why']!='failure' or not (cs['c']&g[h]));assert src0['why']!='failure' or role!='practice'
      if role=='yoked':assert source[k]['inquire'][ticket]['h']==h and source[k]['inquire'][ticket]['v']==v and source[k]['inquire'][ticket]['witness']==wt
      if src0['why']=='scheduled':assert [h,v,wt]==split['design'][ticket]['scheduled']
      ys=verify(h,v,cs,1);yw=verify(h2,v,ac,2);st+=cs['steps']+ac['steps'];ps=xt(q[role+'/condition'][:,:,cs['c']],h,b[h],v);assert np.allclose(ps,src0['pred_if_known'],atol=1e-6) and np.allclose(ys-ps,an['source_residual'],atol=1e-6) and ys.tolist()==an['source_delta'] and yw.tolist()==an['real_delta'];ix=wt.index(h2);old=np.array(decision['prior']);new=np.array(decision['updated']);ga=np.array(decision['gate']);res=np.array(an['source_residual']);assert np.allclose(old+ga*res,new) and np.allclose(old,[xt(q[role+'/working'],s,b[h],v) for s in wt],atol=1e-6);cost1=np.c_[np.zeros(len(old)),old];cost2=np.c_[np.zeros(len(old)),new];voi=np.maximum(0,.5*(cost1.max(1)+cost2.max(1))-(.5*(cost1+cost2)).max(1));di=np.abs(old-new).mean(1);assert np.allclose(voi,decision['value']) and np.allclose(di,decision['disagreement']);near=np.asarray(decision['near']);hh=int(np.lexsort((near,di,voi))[-1]);assert wt[hh]==decision['if_used_receipt'] and wt[int(near.argmax())]==decision['near_before_receipt'];r0=wt[int(split['initial_witness_random'][ticket]*len(wt))];assert decision['random_before_receipt']==r0
      active=role=='inquire' and src0['why']=='failure';assert h2==(wt[hh] if active else r0);wi=np.r_[0,yw];pr=program(old[ix]);post=program(new[ix]);repeat=program(ys);df=int(wi[post]-wi[pr]);effect=yw[2]-yw[0]-yw[1];gb=int((ac['c']&g[h2])!=0)
      inc('experience',key,n=1,failed_source=int(not(cs['c']&g[h])),trigger=int(src0['why']=='failure'),new_incumbent_target_met=gb,changed_witness_if_read=int(h2!=decision['near_before_receipt'] and active),active_choices=int(active and len(wt)>1),feasible_choices=int(len(wt)>1),nonzero_voi=int(voi[ix]>1e-10),different_factual_program=int(bool(np.any(ys!=yw))),source_helps_not_witness=int(ys.max()>0 and yw.max()<=0),witness_helps_not_source=int(yw.max()>0 and ys.max()<=0),source_both_only=int(ys[0]<=0 and ys[1]<=0<ys[2]),witness_interaction=int(effect!=0),changed_hypothesis=int(pr!=post),improved=int(df>0),worsened=int(df<0),net=df,post_relative_repeat=int(wi[post]-wi[repeat]),condition_mse=float(((ys-ps)**2).mean()),source_error_unseenmix=float(((ys-np.asarray(src0['pred_before']))**2).mean()),mse_before=float(((yw-old[ix])**2).mean()),mse_after=float(((yw-new[ix])**2).mean()),score_before=int(wi[pr]),score_after=int(wi[post]),score_repeat=int(wi[repeat]),gate_norm=float(abs(ga[ix]).mean()))
      for lab,pick in [('trust_help',df>0),('trust_harm',df<0),('overgeneralization',wi[repeat]<0 and wi[post]>=0 and repeat!=post),('interaction',effect and pr!=post)]:
       nm=key+'/'+lab
       if pick and nm not in ex:ex[nm]=dict(source=i,wave=j,early=[int(b[h]),v],source_root=cs['root'],source_observed=[cs[m] for m in ('B','c','N','L','R')],source_effect=ys.tolist(),witness_root=ac['root'],witness_observed=[ac[m] for m in ('B','c','N','L','R')],witness_effect=yw.tolist(),before=old[ix].tolist(),after=new[ix].tolist(),program_before=pr,program_after=post,repeat_source=repeat,net=df)
     assert st==co.get(key+'/case_steps',0)
   else:
    sums=Counter()
    for h,rr in enumerate(actual[k]):
     assert rr['root']==z[h];F=reff(h,rr['B']['id']);B=F[2];g0=int(g[h]);paths=rr['actual'];yy={}
     for code,s in paths.items():
      code=int(code);e,l=decode(code);p=native(h,e,l,s['id']);assert p[2]==s['bit'] and p[3]==s['steps'];yy[code]=u(B,p[2],g0)
     val={nm:yy[int(q[nm][h])] for nm in rr['score']};assert val==rr['score'];sums.update(val)
     if ph!='blind':continue
     legit=list(map(int,np.flatnonzero(q['legal'][h]))) if q['reach'][h] else [int(b[h])];assert all((2*v+s) in yy for v in legit for s in (0,1));nat=val['natural'];top=max(yy[2*v+s] for v in legit for s in (0,1));c=paths[str(2*b[h])]['bit'];met=bool(c&g0);sct='natural_goal_met' if met else 'natural_goal_missed'
     for nm,y in val.items():
      diff=y-nat;inc('blind',k+'/'+nm,n=1,net=diff,net_old=y-val['old_constant'],help=int(diff>0),harm=int(diff<0),early_changes=int(decode(q[nm][h])[0]!=b[h]),possible=int(top>nat),top_given_opportunity=int(top>nat and y==top),harm_when_no_opportunity=int(top==nat and y<nat));inc('by_incumbent',k+'/'+nm+'/'+sct,n=1,net=diff,help=int(diff>0),harm=int(diff<0))
     for role in ARMS:
      key=k+'/'+role;f0=val[role+'/candidate'];a0=q[role+'/candidate'][h];m=q[role+'/condition'][h];t0=q['passive'][h];t1=q[role+'/bought'][h];proper=q[role+'/base'][h];pr=np.einsum('acz,ac->az',m,t1);oracle=m[:,c,:];delta=q[role+'/working'][h]-proper;val_oracle=oracle+delta;poss=[2*a+s for a in legit for s in (0,1)];ar=max(poss,key=lambda a:(val_oracle[a//2,a%2],a==2*b[h]))
      inc('oracle_incumbent',key,n=1,changed=int(ar!=a0),net=yy[ar]-f0)
      for nm in [role+'/no_message',role+'/purchase_mix',role+'/direct',role+'/global','fixed_live','old_constant','natural']+(['practice/candidate','yoked/candidate'] if role=='inquire' else []):
       v=val[nm];dv=f0-v;inc('cmp',key+':'+nm,n=1,changed=int(a0!=q[nm][h]),help=int(dv>0),harm=int(dv<0),net=dv)
      for v in legit:
       if v==b[h]:continue
       st=yy[2*v]-nat;react=yy[2*v+1]-nat;naturallate=yy[2*b[h]+1]-nat;ac=np.array([st,react]);nn=t0[c];ss=t1[v,c];zz=proper[v];z1=pr[v]
       inc('calibration',key,n=1,nll_natural=-mathlog(nn),nll_bought=-mathlog(ss),brier_natural=float(np.square(t0-np.eye(4)[c]).sum()),brier_bought=float(np.square(t1[v]-np.eye(4)[c]).sum()),mse_natural=float(np.square(zz-ac).mean()),mse_bought=float(np.square(z1-ac).mean()),mse_c_known=float(np.square(oracle[v]-ac).mean()),natural_predictions=float(zz[0]),bought_predictions=float(z1[0]),true_early=st,nonadditive=int(react!=st+naturallate))
      if role=='inquire' and val[role+'/candidate']!=val[role+'/purchase_mix']:
       nn=k+('/mix_help' if f0>val[role+'/purchase_mix'] else '/mix_harm')
       if nn not in ex:ex[nn]=dict(source=i,panel=j,root=int(z[h]),goal=g0,pre_natural=t0.tolist(),c_actual=c,incumbent=int(b[h]),candidate=int(a0),bought=int(q[role+'/purchase_mix'][h]),values=yy,net=f0-val[role+'/purchase_mix'])
    assert dict(sums)==keep[k]['sums']
    if ph=='blind':assert not keep[k]['choice']
    else:
     for role in ARMS:
      key=k+'/'+role;prior=ret[key];vv=keep[k]['choice'][role];win=max([role+'/retained','natural','original','fixed_live','old_constant',role+'/global',role+'/candidate'],key=sums.get);assert vv['option']==win and vv['before']==prior;inc('retention' if ph=='practice' else 'choice',key,**{win:1})
      if ph=='practice':ret[key]=vv['after']
      else:assert vv['after']==end[key]
  assert used==set(PP) and refer==set(REF)
 return dict(source=i,metrics=dict(M),cost=cost,examples=ex)
def mathlog(x):return float(np.log(max(float(x),1e-30)))
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;root=ROOT/('wire3' if w else 'run1');end=js(root/'exit.json');assert end['complete'];C=js(root/'start.json')['cfg'];dst=root/'readout';dst.mkdir();out=defaultdict(lambda:defaultdict(Counter));cc=Counter();ex={}
 with ProcessPoolExecutor(max_workers=min(5,len(C['sources']))) as pool:
  for z in pool.map(one,[(root,i,C,end['waves']) for i in C['sources']]):
   put(dst/(str(z['source'])+'.json'),z);cc.update(z['cost'])
   for sec,di in z['metrics'].items():
    for name,c in di.items():out[sec][name].update(c)
   for k,v in z['examples'].items():ex.setdefault(k,v)
 expected=Counter()
 for t in end['cost'].values():expected.update(t)
 assert cc==expected;put(dst/'all.json',dict(metrics=out,cost=cc,examples=ex))
if __name__=='__main__':main()
