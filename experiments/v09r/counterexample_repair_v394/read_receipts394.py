"""Independent receipt-level readout: uses no simulator and makes no new choices on the reported results."""
from world394 import *
from concurrent.futures import ProcessPoolExecutor
import argparse
def cc(c,**v):c.update({k:int(s) for k,s in v.items()})
def rows(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for l in f:yield json.loads(l)
def s(b,z,g):return int(score(b,z,g))
def paired(c,va,vb):cc(c,n=1,help=va>vb,hurt=va<vb,tie=va==vb,net=va-vb)
def source(arg):
 r,i,c,last=arg;D=r/str(i);out={k:defaultdict(Counter) for k in ('question','cycles','service','policy','comparisons','reuse','cost','cases')};examples={};proposed=defaultdict(set);pastids=defaultdict(set);known=defaultdict(dict);phaseids=defaultdict(set);ep=Counter();adopts=defaultdict(list);pending=defaultdict(list)
 for ph,j in [(ph,j) for ph,n in [('practice',last['waves']),('trial',1),('blind',c['blind_panels'])] for j in range(n)]:
  loc=D/f'{j:03}_{ph}';z=arr(loc/'public_before.npz');st=js(loc/'state_before.json');qcost=js(loc/'cost.json');pt=qcost['part'];out['cost'][pt].update(qcost['cost']);native={};s4={};s5={};used=set()
  for q in rows(loc/'native.jsonl.gz'):
   typ,n=q[:2]
   if typ=='send4':assert n not in native and n not in s4;s4[n]=q[2:]
   elif typ=='send5':assert n in s4 and n not in native;s5[n]=q[2:]
   else:
    assert typ=='finished' and n not in native;k,h,root,tag,p,b,tr,sb,xe=q[2:];key=k+'_';idx=z[key+'ids'];assert root==idx[h] and len(tr)>=4 and len(tr)<=14 and len(sb)==min(6,len(tr)) and xe==[a[2] for a in tr[:len(sb)]];ky=z[key+'ky'][h].tolist()[1:]+[int(z[key+'ab'][h,p])];assert sb[:4]==[tr[t][1] if v<0 else v for t,v in enumerate(ky)];assert [v[0]+[v[1]] for v in tr[:4]]==z[key+'O'][h].tolist();rx=None;u=-1;v=-1;nom=-1
    if len(tr)>4:
     rk,hh,r0,tg,sl,u,_=s4[n];assert (rk,hh,r0,tg,sl)==(k,h,root,tag,p) and sb[4]==u
     if tag!='reference' and tag.split('/')[-1]!='ref':assert tr[4][0]+[tr[4][1]]==z[key+'o4'][h].tolist()
    if len(tr)>5:
     uu,did,ob5,v=s5[n];assert uu==sb[4] and did==xe[4] and ob5==tr[5][0]+[tr[5][1]] and v==sb[5];nom=ob5[9];rx=(tr[4][0]+[tr[4][1]],ob5,u,did)
    native[n]=(k,h,root,p,b,len(tr),u,v,nom,rx,xe,tag)
  assert len(native)==qcost['cost']['episodes'] and sum(q[5] for q in native.values())==qcost['cost']['steps'];cc(ep,episodes=len(native),steps=sum(q[5] for q in native.values()));zzref={}
  def hit(k,h,val,mode,tag,obj=None,uv=None,cut=None):
   n=val['id'];used.add(n);k0,h0,root,p,b,L,u,v,no,rx,xe,t0=native[n];t=k+'_';assert k==k0 and h==h0 and root==z[t+'ids'][h] and [b,L,u,v,no]==[val[s] for s in ('bit','steps','req4','req5','nom5')];forced=int(z[t+'p0'][h]);a0=int(z[t+'base'][h]);zt=z[t+'g'][h];leg=z[t+'legal'][h];x=z[t+'x'][h];ch=None
   if mode=='reference':assert p==0;return b
   assert p==forced
   if u<0:assert not z[t+'reach'][h];return b
   if mode=='literal':au=a0 if uv[0]<0 else uv[0];av=no if uv[1]<0 else uv[1]
   elif mode=='inherited':au=int(z[t+'b'][h]);av=no
   elif mode=='weights':
    p0=int(z[t+'b'][h]);G=(z[t+'d4'][h]*np.asarray(obj)).sum(1);aa=np.where(leg&(np.arange(4)!=p0))[0];au=int(aa[G[aa].argmax()]) if len(aa) and G[aa].max()>0 else p0;av=no
   else:
    au,ch=apply(obj or [],x,a0,leg);au=a0 if cut=='late_only' else au;av=later(ch,zx(x,*rx) if ch and ch['v']>=0 and ch['after'] else (),no) if no>=0 and cut!='early_only' else no
   assert u==au and (v==int(av) if no>=0 else v==-1);return b
  if pt=='discover':
   ins=js(loc/'ordinary_practice_drawn_before_service.json');F=js(loc/'own_first_attempts.json');qs=js(loc/'questions_before_interventions.json');E0=js(loc/'experienced_interventions.json');new=js(loc/'new_explanations.json')
   prev={key:set(value) for key,value in pastids.items()}
   for k in K:
    t=k+'_';sched=ins[k]['prospective'];base=z[t+'base'];goal=z[t+'g']
    for h,q in enumerate(F[k]):
     B0=hit(k,h,q['ref'],'reference','ref');old=hit(k,h,q['anchor'],'policy','old');yy=s(B0,old,goal[h])
     for a in ARMS:
      nm=k+'/'+a;b=hit(k,h,q[a],'policy',a,st[nm]['ret']);real=s(B0,b,goal[h]);paired(out['service'][nm],real,yy);cc(out['service'][nm],steps=q[a]['steps'],target_met=b&goal[h]!=0)
    for ar in ARMS:
     nm=k+'/'+ar;stats=out['question'][nm];cards=qs[nm];cash=c['credit']-len(goal)*4;seen=set()
     for card,rec in zip(cards,E0[nm]):
      h,u,v=card['h'],card['u'],card['v'];rt=int(z[t+'ids'][h]);assert cash>=70 and h not in seen and rt==rec['root'] and h==rec['h'] and u==rec['u'] and v==rec['v'];seen.add(h);ab=int(base[h]);leg=z[t+'legal'][h];assert leg[u] and (u!=ab or leg.sum()==1) and v in range(4) and np.allclose(np.sum(z[t+'heads'][h],axis=2),1,atol=3e-6);own=F[k][h][ar];trig=card['failed_trigger'];origin=nm if trig else k+'/practice';assert set(card['memory'])<=prev.get(origin,set())
      if trig:assert own['id']==card['failure_id'] and own['bit']==card['own_terminal'] and not own['bit']&goal[h] and ar=='directed'
      else:
       a0=sched[str(h)];assert (a0['u'],a0['v'])==(u,v) and card['random'] and a0['memory']==card['memory'] and a0['event_p']==card['event_p']
      assert rec['B']==F[k][h]['ref']['bit'] and rec['ref']==F[k][h]['ref']['id'];Y=[];bits=[]
      for z0,rs in enumerate(rec['paths']):
       uu=(-1,u)[z0//2];vv=(-1,v)[z0%2];bt=hit(k,h,rs,'literal',ar,(None),(uu,vv));bits.append(bt);Y.append(s(rec['B'],bt,goal[h]))
      assert bits==rec['bits'] and Y==rec['Y'] and bits[0]==F[k][h]['anchor']['bit'];b4=Y[2]-Y[0];b5=Y[1]-Y[0];both=Y[3]-Y[0];inter=both-b4-b5;ev=[b4>0,b5>0,both>0 and b4<=0 and b5<=0,min(Y)<Y[0]];assert ev==rec['effects'] and inter==rec['interaction'];cash-=rec['bill'];assert rec['bill']==sum(x['steps'] for x in rec['paths'])+F[k][h]['ref']['steps'];newst=out['cases'][nm+('/targeted' if trig else '/ordinary')];pp=card['event_p']
      for dest in (stats,newst):
       cc(dest,n=1,triggered=trig,recalls=bool(card['memory']),own_forecast=origin==nm,shared_practice_forecast=origin!=nm,help4=b4>0,hurt4=b4<0,help5=b5>0,hurt5=b5<0,help_whole=both>0,hurt_whole=both<0,only_combined=ev[2],baseline_consensus=z[t+'cons'][h],rescue_consensus=z[t+'cons'][h] and max(Y)>Y[0],interaction=inter!=0,strict_flip=(Y[1]-Y[0])*(Y[3]-Y[2])<0,each_helps_but_combined_not=b4>0 and b5>0 and both<=0,bill=rec['bill'],any_help=max(Y)>Y[0],any_harm=min(Y)<Y[0]);dest['brier_sum']+=float(np.sum((np.asarray(pp)-ev)**2))
      for name,yes in [('joint_only',ev[2] and bool(z[t+'cons'][h])),('opposite_late',int((Y[1]-Y[0])*(Y[3]-Y[2]))<0),('harm',both<0)]:
       if yes and nm+'/'+name not in examples:examples[nm+'/'+name]=dict(source=i,wave=j,root=rt,g=int(goal[h]),consensus=bool(z[t+'cons'][h]),u=[ab,u],v=v,B=rec['B'],bits=bits,Y=Y,actual4=[native[rs['id']][10][4] for rs in rec['paths']],nom5=[rs['nom5'] for rs in rec['paths']],issued_p=pp,learned_from=card['memory'])
      known[nm][rt]=(rec['fold'],max(Y)>Y[0]);phaseids[nm+'/D'].add(rt)
     for rec in E0[nm]:assert rec['root'] not in pastids[nm];pastids[nm].add(rec['root'])
     if len(E0[nm])<len(cards):assert cash<70
     if nm in new:
      q=new[nm]['proposal'];stt=out['cycles'][nm];cc(stt,searches=1,new_proposal=q is not None)
      if q:
       assert q['positive_witness'] in known[nm] and known[nm][q['positive_witness']][0]==1;proposed[nm].add(q['generation']);cc(stt,joint_proposals=q['u']>=0 and q['v']>=0,late_contingent=bool(q['after']),scope_len=len(q['gate']))
  elif pt in ('challenge','judge'):
   C=js(loc/'prospective_scope_trial.json');rs=js(loc/'tried_whole_policies.json');change=js(loc/'changes_after_trial.json')
   for k in K:
    t=k+'_';go=z[t+'g']
    for ar in ARMS:
     nm=k+'/'+ar;ca=C[nm];r0=ca['draft'];f0=ca['refine'];state=st[nm];stt=out['cycles'][nm];seen=phaseids[nm+'/C' if pt=='challenge' else nm+'/J']
     if ca['stage']==pt:
      wh=np.where(z[t+'reach']&inside_gate(r0,z,t))[0];assert len(wh)==ca['eligible'] and set(ca['draw'])<=set(map(int,wh)) and r0['generation'] in proposed[nm];cc(stt,**{pt+'_opportunities':len(wh)})
     assert len(rs[nm])==len(ca['draw'])
     for h,m in zip(ca['draw'],rs[nm]):
      assert m['h']==h;rt=m['root'];assert rt not in seen;seen.add(rt);B0=hit(k,h,m['ref'],'reference','ref');yy={}
      for name,v in m['paths'].items():
       ex=r0 if name=='draft' else f0 if name=='refine' else None;obj=([ex] if ex is not None else [])+state['ret'];bb=hit(k,h,v,'policy',name,obj);yy[name]=s(B0,bb,go[h])
      assert yy==m['y'];dx=yy['draft']-yy['ret'];cc(stt,**{pt+'_tested':1,pt+'_initial_help':dx>0,pt+'_initial_harm':dx<0})
      if pt=='judge':
       dd=yy['refine']-yy['draft'];cc(stt,revision_help=dd>0,revision_hurt=dd<0,revision_net=dd,avoided_bad=dd>0 and dx<0,lost_good=dd<0 and dx>0);pending[nm].append([dx,yy['refine']-yy['ret']])
     if nm in change:
      vv=change[nm];event=vv['event'];cc(stt,**{event:1})
      if event=='judge':
       dlt=np.array(pending[nm]).reshape(-1,2).sum(0);choice=('ret','refine','draft')[int(np.argmax([0,dlt[1],dlt[0]]))];assert vv['diff']==dlt.tolist() and vv['pick']==choice;cc(stt,**{'take_'+choice:1});pending[nm]=[];adopts[nm].append([j,vv['n'],choice,vv['diff']])
  else:
   F=js(loc/'frozen_controllers_before_first_task.json');D0=js(loc/'scored_tasks.json');native_summary=js(loc/'summary.json');selected=js(D/'chosen_before_blind.json')
   for k,rs in D0.items():
    t=k+'_';g=z[t+'g'];local=defaultdict(Counter)
    for h,q in enumerate(rs):
     B0=q['paths']['reference']['bit'];ys={}
     for name,(mode,obj,cut) in F[k].items():
      bt=hit(k,h,q['paths'][name],mode,name,obj,cut=cut);ys[name]=s(B0,bt,g[h])
     assert ys==q['y'];old=ys['anchor'];cons=bool(z[t+'cons'][h]);reach=bool(z[t+'reach'][h])
     for tag,yy in ys.items():
      cc(local[tag],n=1,net=yy,relative=yy-old,help=yy>old,hurt=yy<old);path=q['paths'][tag];anch=q['paths']['anchor'];cc(out['reuse'][ph+'/'+k+'/'+tag],covered=reach,changed_early=path['req4']!=anch['req4'],late_acted=path['nom5']>=0 and path['req5']!=path['nom5'],joint_changed=path['req4']!=anch['req4'] and path['nom5']>=0 and path['req5']!=path['nom5'],consensus=reach and cons,help_consensus=reach and cons and yy>old,harm_consensus=reach and cons and yy<old)
     if ph=='blind':
      for a,b in [('directed','practice'),('directed','directed/weights'),('directed','directed/early_only'),('directed','directed/late_only'),('directed/refine','directed/draft'),('directed','inherited'),('directed/selected','practice/selected')]:
       paired(out['comparisons'][k+'/'+a+' vs '+b],ys[a],ys[b])
      for a in ARMS:
       if ys[a]!=old and (ys[a]>old or ys[a]<old):
        key=k+'/'+a+('/kept_help' if ys[a]>old else '/kept_harm')
        if key not in examples:
         cv=q['paths'][a];rx=native[cv['id']][9];base=int(z[t+'base'][h]);u,rule=apply(F[k][a][1],z[t+'x'][h],base,z[t+'legal'][h]);examples[key]=dict(source=i,panel=j,root=q['root'],g=int(g[h]),B=B0,consensus=cons,old=q['paths']['anchor'],actual=cv,generation=rule['generation'] if rule else None,rule=rule,old_y=old,new_y=ys[a])
    assert local==native_summary[k]
    if ph=='trial':
     for a in ARMS:assert selected[k+'/'+a]==max(('anchor',a,a+'/weights','inherited'),key=lambda v:local[v]['net'])
    for name,q in local.items():out['policy'][ph+'/'+k+'/'+name].update(q)
  assert used==set(native)
 for k in K:
  for ar in ARMS:
   nm=k+'/'+ar;ds=[phaseids[nm+'/'+q] for q in ('D','C','J')];assert sum(map(len,ds))==len(set.union(*ds))
 return dict(source=i,**out,examples=examples,physical=ep,adopts=adopts)
def inside_gate(q,z,t):
 from hyp394 import inside
 return inside(q['gate'],z[t+'x'])&(True if q['u']<0 else z[t+'legal'][:,q['u']])
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();r=E/('wire2' if a.wire else 'run1');assert js(r/'exit.json')['complete'];c=js(r/'start.json')['cfg'];end=js(r/'practice_end.json');p=r/'readout2';p.mkdir();out=defaultdict(lambda:defaultdict(Counter));ex={};co=Counter()
 with ProcessPoolExecutor(max_workers=min(6,len(c['sources']))) as pp:
  for v in pp.map(source,[(r,i,c,end) for i in c['sources']]):
   put(p/(str(v['source'])+'.json'),v);co.update(v['physical'])
   for key,m in v.items():
    if key in ('source','examples','physical','adopts'):continue
    for nm,stats in m.items():out[key][nm].update(stats)
   for nm,val in v['examples'].items():ex.setdefault(nm,val)
 assert co['episodes']==sum(v['episodes'] for v in js(r/'exit.json')['cost'].values());put(p/'summary.json',dict(**out,examples=ex,physical=co))
if __name__=='__main__':main()

