"""Independent trajectory adjudication of the downstream experiments; never imports a learner or a simulator."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import json,gzip,argparse
P=Path(__file__).resolve().parent
def j(p):return json.loads(p.read_bytes())
def put(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def read(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for l in f:yield json.loads(l)
def u(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
def one(args):
 i,r,C=args;home=r/str(i);see={'U':set(),'T':set()};sel=j(home/'selected_before_blind.json');cum={k:Counter() for k in see};M=defaultdict(Counter);cc=Counter();examples={};end=j(home/'end.json')
 for ph,num in [('practice',C['train_waves']),('trial',C['trial_waves']),('blind',C['blind_waves'])]:
  for panel in range(num):
   d=home/f'{panel:03}_{ph}';cost=Counter(j(d/'cost.json')['counts']);cc.update(cost);prefix={};raw={};ref={};used=set();refd=set();steps=0;s0=0;prefix_steps=0;seq=defaultdict(list);stage={}
   for row in read(d/'actual.jsonl.gz'):
    if row[0]=='stage':
     _,k,x=row;stage[k]=x;seq[k].append(x);continue
    if row[0]=='prefix':
     _,k,h,root,e,t,ob,sub,did=row;assert (k,h,e,t) not in prefix and len(sub)==len(did)<=t and (ob is None or len(sub)==t)
     prefix[k,h,e,t]=(ob,sub,did,stage[k],root);prefix_steps+=len(sub);continue
    _,sid,k,h,root,e,t,a,v,tr,req,did=row;assert row[0]=='finish' and sid==v['id'] and (k,sid) not in raw and v['steps']==len(tr)==len(req)==len(did) and did==[z[2] for z in tr]
    for tm in range(5,len(tr)):assert req[tm]==(e if tm==5 and e>=0 else a if tm==t and a>=0 else tr[tm][1])
    assert v['fired']==(t>=0 and len(tr)>t) and v['got']==(did[t] if v['fired'] else None)
    raw[k,sid]=(h,root,e,t,a,v,tr,req,did,stage[k]);steps+=len(tr)
   for row in read(d/'ref.jsonl.gz'):
    if row[0]=='finished':
     _,sid,k,h,root,tag,p,b,tr,req,did=row;assert tag=='reference' and (k,sid) not in ref and did==[m[2] for m in tr[:len(req)]];s0+=len(tr);ref[k,sid]=(h,root,b,len(tr))
   assert (len(raw)+len(ref),steps+s0,prefix_steps,len(ref))==(cost['episodes'],cost['steps'],cost['prefix_steps'],cost['reference'])
   for k in ['U','T']:
    assert seq[k]==['preassign','initial_experiments','cross_trial','target_live','target_choices','settle']
    get=lambda key:j(d/(k+'_'+key+'.json'));pool,source,hy,xx,calls,result,done=map(get,['pool','source_experiments','hypotheses_before_cross','cross_facts','committed_before_target_outcome','actual_target_actions','settled'])
    roots=pool['roots'];nat=pool['nat'];g=pool['g'];S,T=map(set,[pool['source'],pool['target']]);assert not S&T and S|T==set(range(len(roots))) and len(set(roots))==len(roots) and not set(roots)&see[k];see[k].update(roots)
    def inc(sub,**v):M[ph+'/'+k+'/'+sub].update(v)
    def R(h,v):key=k,v['id'];refd.add(key);assert ref[key]==(h,roots[h],v['bit'],v['steps']);return v['bit']
    def G(h,cmd,v,phases):
     key=(k,v['id']);used.add(key);z=raw[key];assert z[:6]==(h,roots[h],*cmd,v) and z[9] in phases;return z
    def pref(h,e,t,z0):
     ob,sub,did,st,root=prefix[k,h,e,t];assert root==roots[h] and sub==z0[7][:t] and did==z0[8][:t] and ob==(z0[6][t][0]+[z0[6][t][1]] if len(z0[6])>t else None);return ob
    for hh,ac in source['profiles'].items():
     h=int(hh);assert h in S and set(ac)==set('0123');z0=G(h,[0,-1,-1],ac['0'],['initial_experiments']);p=pref(h,-1,5,z0);assert p[9]==nat[str(h)];R(h,source['refs'][hh])
     for aa,rec in ac.items():G(h,[int(aa),-1,-1],rec,['initial_experiments'])
    costs=Counter()
    for pl,case,cs,ii,fa,ca,ac,an in zip(pool['plans'],hy['tickets'],hy['candidates'],hy['chosen'],xx,calls,result,done['cases'],strict=True):
     h,t=case['h'],case['t'];n=nat[str(h)];bad,good=case['bad'],case['good'];assert [h,t] in pl['options'] and h in S and t in T and g[h]==g[t] and nat[str(t)]==n and h==ca['h'] and t==ca['t'];fs=source['profiles'][str(h)];bb=R(h,source['refs'][str(h)]);rb=G(h,[bad,-1,-1],fs[str(bad)],['initial_experiments']);rg=G(h,[good,-1,-1],fs[str(good)],['initial_experiments']);dy=u(bb,rg[5]['z'],g[h])-u(bb,rb[5]['z'],g[h]);tb,tg=rb[6],rg[6]
     inc('access',tickets=1,with_test=int(bool(ii)),positive_contrast=int(dy>0),delayed_positive=int(dy>0 and case['delayed']),alternatives=int(len(cs)>1),same_public_early_end_diff=int(len(tb)>6 and len(tg)>6 and tb[5][2]==tg[5][2] and tb[6][:2]==tg[6][:2] and rb[5]['z']!=rg[5]['z']))
     if ii:
      assert case['ts']==[a for a in range(6,min(len(tb),len(tg))) if tb[a][2]!=tg[a][2]]==[v['t'] for v in cs] and dy==case['gap'] and dy>=0 and case['delayed']==(tb[5][2]==tg[5][2] and tb[6][:2]==tg[6][:2])
      inc('access',learned_not_first=int(ii['learned']!=0),learned_not_random=int(ii['learned']!=ii['random']))
      if ph!='practice':assert ii['learned']==max(range(len(cs)),key=lambda q:cs[q]['rank'])
     bt=R(t,an['target_ref']);cmd=ca['commands'];outs={a:G(t,v,ac[a],['target_choices']) for a,v in cmd.items()};orig=outs['keep'];pref(t,-1,5,orig);assert cmd['keep']==[bad,-1,-1] and cmd['natural']==[n,-1,-1] and cmd['early_only']==[good,-1,-1]
     gains={a:u(bt,z[5]['z'],g[t])-u(bt,orig[5]['z'],g[t]) for a,z in outs.items()};assert gains==an['target_scores']
     if ph=='trial':cum[k].update(gains)
     if ph=='blind':assert cmd['selected']==cmd[sel['selected'][k]] and ac['selected']==ac[sel['selected'][k]]
     for key,v in gains.items():
      ng=v-gains['natural'];inc('target/'+key,n=1,net=v,help=int(v>0),harm=int(v<0),natural_net=ng,natural_help=int(ng>0),natural_harm=int(ng<0),changed=int(cmd[key]!=cmd['keep']),later_submitted=int(outs[key][5]['fired']))
     for a,b in [('after','before'),('after','wrong'),('after','always'),('after','first_after'),('after','random_after'),('always','literal'),('early_only','natural')]:
      dz=gains[a]-gains[b];inc('compare/'+a+':'+b,n=1,changed=int(cmd[a]!=cmd[b]),better=int(dz>0),worse=int(dz<0),net=dz)
     for role,ix in ii.items():
      p=cs[ix];tm=p['t'];ev=fa[role];assert p['goal']==tg[tm][2] and p['bad']==tb[tm][2] and p['nom']==tb[tm][1] and p['goal']!=p['bad']
      f=G(h,[bad,tm,p['inverse']],ev['f'],['cross_trial']);v=G(h,[good,tm,p['reverse']],ev['r'],['cross_trial']);lit=G(h,[bad,tm,p['goal']],ev['literal'],['cross_trial'])
      for pa,z0 in [(f,rb),(v,rg),(lit,rb)]:assert pa[6][:tm]==z0[6][:tm] and pa[6][tm][:2]==z0[6][tm][:2] and pa[7][:tm]==z0[7][:tm]
      costs[k+'/'+role+'/probe_steps']+=f[5]['steps']+v[5]['steps'];fd=u(bb,f[5]['z'],g[h])-u(bb,rb[5]['z'],g[h]);rd=u(bb,rg[5]['z'],g[h])-u(bb,v[5]['z'],g[h]);fdid=f[8][tm]==p['goal'];rdid=v[8][tm]==p['bad'];fyes=f[5]['z']==rg[5]['z'];ryes=v[5]['z']==rb[5]['z'];assert [fd,rd,(fd+rd)/2,fdid,rdid,fyes,ryes]==ev['evidence']
      # Only distinct ends distinguish "stay" from "exchange." Literal sends the desired actual action as a command.
      d0=rb[5]['z']!=rg[5]['z'];agg=dict(n=1,f_delivered=int(fdid),r_delivered=int(rdid),literal_delivered=int(lit[8][tm]==p['goal']),literal_net=u(bb,lit[5]['z'],g[h])-u(bb,rb[5]['z'],g[h]),forward=fd,reverse=rd,help=int(fd>0),harm=int(fd<0),oriented2=fd+rd)
      if d0:
       agg.update(distinct=1,forward_exchange=int(fyes),reverse_exchange=int(ryes),both_exchange=int(fyes and ryes),both_stay=int(f[5]['z']==rb[5]['z'] and v[5]['z']==rg[5]['z']),forward_neither=int(f[5]['z'] not in [rb[5]['z'],rg[5]['z']]),delivered_distinct=int(fdid),delivered_exchange=int(fdid and fyes))
      for grp in ['cross/'+role]+(['delayed/'+role] if case['delayed'] and dy>0 else []):inc(grp,**agg)
      pr=ca['pred'][role];reached=pref(t,bad,tm,orig) is not None;assert reached==pr['live'] and pr['time']==tm and pr['desired']==p['goal'];vc=[bad,tm,pr['a']] if reached else cmd['keep'];tc=cmd['after' if role=='learned' else role+'_after'];assert tc==(vc if pr['after']>0 else cmd['keep'])
      if role=='learned':assert cmd['before']==(vc if pr['before']>0 else cmd['keep']) and cmd['always']==vc and cmd['wrong']==(vc if pr['wrong']>0 else cmd['keep'])
      test=G(t,vc,an['extra_tested'][role],['target_choices','settle']);dy1=u(bt,test[5]['z'],g[t])-u(bt,orig[5]['z'],g[t]);inc('transfer/'+role,n=1,reached=int(reached),good_if_tested=int(dy1>0),harm_if_tested=int(dy1<0),source_worked=int(fd>0),target_works_after_source_success=int(fd>0 and dy1>0),target_harm_after_source_success=int(fd>0 and dy1<0),delivered_at_target=int(reached and test[5]['got']==p['goal']),target_nonzero=int(dy1!=0))
      if ph=='blind' and role=='learned':
       for tag,yes in [('cross_help',fd>0 and dy>0 and case['delayed']),('cross_wrong',fd<0 and dy>0),('transfer_loss',gains['after']<gains['before']),('transfer_gain',gains['after']>gains['before'])]:
        if yes and tag not in examples:examples[tag]=dict(source=i,k=k,panel=panel,roots=[roots[h],roots[t]],t5=[bad,good],t5_delivered=[tb[5][2],tg[5][2]],time=tm,desired=p['goal'],asked=p['inverse'],got=f[5]['got'],ends=[rb[5]['z'],rg[5]['z'],f[5]['z'],v[5]['z']],target_choices=[cmd['before'],cmd['after']],target_change=gains['after']-gains['before'])
    assert all(cost[a]==v for a,v in costs.items())
   assert used==set(raw) and refd==set(ref)
 assert cc==end['cost'] and all(cum[k]==sel['scores'][k] and sel['selected'][k]==max(sel['menu'],key=cum[k].get) for k in see)
 return dict(id=i,metrics=dict(M),cost=cc,examples=examples,selection=sel['selected'])
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);r=P/p.parse_args().run;assert j(r/'exit.json')['complete'];C=j(r/'start.json')['cfg'];o=r/'readout';o.mkdir();cs=Counter();M=defaultdict(Counter);ee={};s={}
 with ProcessPoolExecutor(max_workers=min(4,len(C['sources']))) as pool:
  for row in pool.map(one,[(i,r,C) for i in C['sources']]):
   put(o/(str(row['id'])+'.json'),row);s[row['id']]=row['selection'];cs.update(row['cost'])
   for k,v in row['metrics'].items():M[k].update(v)
   for k,v in row['examples'].items():ee.setdefault(k,v)
 put(o/'all.json',dict(cost=cs,metrics=dict(M),examples=ee,selection=s));print(len(s),cs['episodes'],cs['steps'],cs['prefix_steps'])
if __name__=='__main__':main()
