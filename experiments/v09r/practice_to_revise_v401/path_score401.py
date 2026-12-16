"""Read finished prospective records. No trainer/plant/policy calls. Primary contrasts use matched recipients and count roots."""
from pathlib import Path
import json,gzip,sys,csv,pickle
from collections import Counter,defaultdict
import numpy as np
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def u(r,y,g):return -1 if r&~y else int(bool(g&~r&y))
def obs(l,r,delta,cut):
 ix=next((i for i,(a,b) in enumerate(zip(l,r)) if a[2]!=b[2]),None)
 if ix is None:assert l==r and delta==0
 return [delta,int(ix is not None),int(ix is not None and ix>cut)]
def native(r,model):
 with (model/'reference_paths.pkl').open('rb') as f:histor=pickle.load(f)
 cc=Counter();cases=[];exit0=j(r/'exit.json');assert exit0['complete']
 for p in sorted(r.glob('[0-7]/*_blind/cases.json')):
  d=p.parent;i=int(d.parent.name);w=int(d.name[:3]);D=j(p);meter=Counter()
  for k in 'UT':
   R={};A={};endix={};ts={};hyp={};lock={};issue={}
   with gzip.open(d/'paths.jsonl.gz','rt',encoding='utf8') as f:
    for t,l in enumerate(f):
     if not l.startswith('["'+k+'"'):continue
     v=json.loads(l);kind=v[2]
     if kind in ('anchor','miss'):
      ai,h,rt,b,g,e,when=v[3:10];meter['prefixes']+=1;meter['prefix_steps']+=len(v[12]) if kind=='anchor' else len(v[10]);cc[k+'/scheduled']+=1
      if kind=='anchor':A[ai]=v;cc[k+'/reachable_anchors']+=1
     elif kind=='issue_question':issue[v[3]]=t,v[4]
     elif kind=='tape':ts[v[3],v[4]]=t
     elif kind=='end':
      sid,ai,h,rt,tape,kind,plan,tag,bit,tr,su,dc,cards=v[3:];assert sid not in R;R[sid]=v;endix[sid]=t;meter['episodes']+=1;meter['steps']+=len(tr);meter['references']+=kind=='ref';a=A[ai];cut=a[10];assert (h,rt)==(a[4],a[5])
      if kind!='ref':
       assert tr[cut][0]+[tr[cut][1]]==a[11] and su[:cut]==a[12] and [q[2] for q in tr[:cut]]==a[13]
       assert (plan!=4 or dc is None) and (plan!=5 or dc is None or dc[0]>cut)
       if plan<4:assert dc==[cut,plan] and plan!=a[11][9]
       for j1 in range(cut,len(tr)):assert su[j1]==(dc[1] if dc and dc[0]==j1 else tr[j1][1])
     elif kind=='hypotheses':hyp[v[3],v[4]]=(t,v)
     elif kind=='choices_locked':lock[v[3]]=(t,v)
   for c in D[k]:
    a=c['anchor'];cu=c['cut'];g=c['goal'];n=c['nom'];legs=c['opts'];q=c['q'];ps=c['proposals'];ri,li,wi=c['obs_ids'];R0,L,W=R[ri],R[li],R[wi];rst=lambda row:u(R0[11],row[11],g);oo=obs(L[12],W[12],rst(L)-rst(W),cu);assert oo==c['obs'] and (L[9],W[9])==(q,5) and (R0[7],L[7],W[7])==(0,0,0) and issue[a][0]<ts[a,0] and c['selected']==lock[a][1][4]
    labels=np.zeros((len(c['future']),6,3));bits=np.zeros((len(labels),6),int);cost0=sum(len(R[z][12]) for z in (ri,li,wi));costs={}
    for name,pp in ps.items():
     hi,hv=hyp[a,name];assert hv[6]==pp['p'] and hv[7]==pp['first'] and max(endix[z] for z in [ri,li,wi])<hi<ts[a,1]
     if name=='foreign':
      kk=(g,n,q,-1,*map(int,oo));assert pp['donor0'] in histor[kk][1] and pp['donor0']!=c['root']
     if 'choice' not in pp:continue
     z,cl,cr=pp['proof'];rs,sl,sr=R[z],R[cl],R[cr];vv=u(rs[11],sl[11],g)-u(rs[11],sr[11],g);co=obs(sl[12],sr[12],vv,cu);assert [sl[9],sr[9],rs[7],sl[7],sr[7]]==[pp['p'],4,1,1,1] and co==pp['conf'] and max(endix[q0] for q0 in [z,cl,cr])<lock[a][0] and c['selected'][name]==(pp['p'] if pp['post'][0]>0 else 4);costs[name]=cost0+sum(len(R[s][12]) for s in (z,cl,cr))
     if name=='foreign':
      kk=(g,n,q,pp['p'],*map(int,co));assert pp['donor1'] in histor[kk][1] and pp['donor1']!=c['root']
    for t,(s,ids) in enumerate(c['pathids']):
     assert lock[a][0]<ts[a,t+2]<endix[s] and R[s][7]==t+2;rr=R[s][11];cl=R[ids['4']];bits[t,n]=bits[t,4]=cl[11]
     for p0 in [4,*legs]:
      row=R[ids[str(p0)]];assert row[4]==a and row[7]==t+2 and row[9]==p0;v=u(rr,row[11],g)-u(rr,cl[11],g);dv=obs(row[12],cl[12],v,cu)[1];dd=(len(row[12])-len(cl[12]))/9;tar=[v,dv,dd];assert max(abs(x-y) for x,y in zip(tar,c['future'][t][str(p0)]))<1e-6;labels[t,p0]=tar;bits[t,p0]=row[11]
    ctx=dict(source=i,track=k,panel=w,root=c['root'],family=(i,k,w,c['root']),goal=g,q=q,cut=cu,course_diff=(L[12]!=W[12]),state_diff=any(x[0]!=y[0] for x,y in zip(L[12],W[12])),zero=(c['obs'][0]==0),probe=c['obs'],legs=legs,r=c,paths=labels,bits=bits,cost=costs);cases.append(ctx)
  assert meter==Counter(j(d/'cost.json')['native']);cc.update(meter)
 for key,v in exit0['cost'].items():assert cc[key]==v
 return cc,cases
def vsum(c,k):return sum(float(r[k]) for r in c)
def summary(cases):
 allout={};examples=[];by=[]
 for group in ['all','U','T','zero_with_public_change']+['source_'+str(i) for i in sorted(set(c['source'] for c in cases))]:
  rows=[c for c in cases if group=='all' or group==c['track'] or (group=='zero_with_public_change' and c['zero'] and c['state_diff']) or group=='source_'+str(c['source'])];methods={};comp={}
  for m in ['process','coarse','unread','foreign']:
   cs=[c for c in rows if m in c['r']['selected']];arr=Counter()
   for c in cs:
    p=c['r']['proposals'][m];Y=c['paths'];legs=c['legs'];ch=p['choice'];nom=p['p'];pre=p['before'];xx=np.array(p['first']);z=np.array(p['post']);units=Y.mean(0);eps=len(Y);arr['gain_sum']+=units[ch,0];arr['goal_hit_sum']+=np.mean((c['bits'][:,ch]&c['goal'])!=0);arr['moved']+=ch!=4;arr['chose_wait']+=ch==5;arr['bought_wait']+=nom==5;arr['test_changed_choice']+=(ch!=pre);arr['test_choice_gain_sum']+=units[ch,0]-units[pre,0];arr['diag_steps']+=c['cost'][m];arr['predicted_gain_sum']+=z[0];arr['tested_nom_actual_gain_sum']+=units[nom,0];arr['n']+=1
    for j1,k0 in enumerate(['utility_mse','divergence_brier','duration_mse']):
     arr['proposed_'+k0]+=np.mean((Y[:,:,j1][:,legs]-xx[None,:,j1])**2);arr['confirmed_'+k0]+=np.mean((Y[:,nom,j1]-z[j1])**2)
   n=len(cs);methods[m]=(dict(n=n,average_gain=arr['gain_sum']/n,goal_rate=arr['goal_hit_sum']/n,acted=int(arr['moved']),waited=int(arr['chose_wait']),confirm_changed=int(arr['test_changed_choice']),mean_confirmation_value=arr['test_choice_gain_sum']/n,mean_logical_diag_steps=arr['diag_steps']/n,paid_complete_runs=6*n,tested_prediction=arr['predicted_gain_sum']/n,tested_actual=arr['tested_nom_actual_gain_sum']/n,**{z:arr[z]/n for z in arr if 'brier' in z or 'mse' in z}) if n else dict(n=0))
  for baseline in ['coarse','unread','foreign']:
   rr=Counter()
   for c in rows:
    pp=c['r']['proposals'];sel=c['r']['selected']
    if baseline not in sel:continue
    ch,other=sel['process'],sel[baseline];Y=c['paths'].mean(0);dd=Y[ch,0]-Y[other,0];rr.update(n=1,nom_changed=int(pp['process']['p']!=pp[baseline]['p']),changed=int(ch!=other),help=int(dd>0),hurt=int(dd<0),tie=int(dd==0));rr['gain_sum']+=dd
    if group=='all' and baseline=='coarse' and dd!=0:examples.append(dict(source=c['source'],track=c['track'],root=c['root'],frame=c['r']['frame'],q=c['q'],probe=c['probe'],nominees=[pp[m]['p'] for m in ['process',baseline]],choices=[ch,other],accepted_predictions=[pp[m]['post'] for m in ['process',baseline]],actual_new_suffix_gain=[(v[ch,0]-v[other,0]) for v in c['paths']],real_confirmation={m:pp[m]['conf'] for m in ['process',baseline]},course_changed=c['state_diff']))
   comp[baseline]=dict(rr);comp[baseline]['mean_gain']=(rr['gain_sum']/rr['n'] if rr['n'] else None)
  allout[group]=dict(cases=len(rows),zero=sum(c['zero'] for c in rows),public_state_diff_despite_zero=sum(c['zero'] and c['state_diff'] for c in rows),methods=methods,process_minus=comp)
 return dict(groups=allout,contrasting_examples=sorted(examples,key=lambda c:-abs(sum(c['actual_new_suffix_gain'])))[0:30])
if __name__=='__main__':
 r=P/sys.argv[1];m=P/sys.argv[2];o=P/sys.argv[3];cc,c=native(r,m);out=summary(c);out['cost']=cc;out['training']=j(m/'receipt.json')
 with o.open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,separators=(',',':'),default=lambda v:v.item())
 print(len(c),'verified native families;',out['groups']['all']['process_minus'])
