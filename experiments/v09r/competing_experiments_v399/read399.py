"""Read saved native trajectories and submitted programs, not the simulator or trained network."""
from pathlib import Path
import json,gzip,argparse
import numpy as np
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent;K=['U','T'];N=['ind','none','active','random','contrast','terminal','misbound','both','follow'];VAL=np.arange(-2,3)
def j(p):return json.loads(p.read_bytes())
def put(p,x):
 with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,separators=(',',':'),default=lambda v:v.tolist())
def u(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
def pick(v,n):
 i=int(np.argmax(v));return n if v[n]>=v[i]-1e-12 else i
def lines(p):
 with gzip.open(p,'rt',encoding='utf8') as f:
  for l in f:yield json.loads(l)
def raw(d):
 ob={};fr={};rf={};st={};pending={};series=defaultdict(list)
 for z in lines(d/'paths.jsonl.gz'):
  op=z[0]
  if op=='phase':k,p=z[1:];st[k]=p;series[k].append(p);continue
  if op=='receipt':
   _,k,h,early,p=z;assert st[k]=='prefix' and (k,h) not in ob;ob[k,h]=early,p;continue
  if op=='send5':_,sid,k,h,rt,early,did,o5,a=z;pending[k,sid]=(h,rt,early,did,o5,a);continue
  _,sid,k,h,rt,act,bit,tr,req,exe=z;assert op=='finish' and (k,sid) not in fr;early,p=ob[k,h];assert tr and p['root']==rt and exe==[q[2] for q in tr[:len(req)]] and (len(req)<=4 or req[4]==early)
  if len(tr)>5:assert pending.pop((k,sid))==(h,rt,early,tr[4][2],tr[5][0]+[tr[5][1]],act) and act==req[5] and p['o5']==tr[5][0]+[tr[5][1]]
  else:assert act==-3
  nx=tuple(tr[6][0]+[tr[6][1]]) if len(tr)>6 else ();fr[k,sid]=(st[k],h,rt,act,bit,len(tr),exe[5] if len(exe)>5 else -3,nx)
 assert not pending and all(series[k]==['prefix','ordinary_source','chosen_probe','second_probe','actual_nominated','full_practice'] for k in K)
 for z in lines(d/'references.jsonl.gz'):
  if z[0]=='finished':
   _,sid,k,h,rt,tag,p,b,tr,req,exe=z;assert tag=='reference' and exe==[t[2] for t in tr[:len(req)]];rf[k,sid]=h,rt,b,len(tr)
 return ob,fr,rf
def one(args):
 i,r,C=args;home=r/str(i);seen={k:set() for k in K};prior={k:set(map(int,np.load(P/'warm'/f'{i}{k}.npz')['rt'])) for k in K};newer={k:set() for k in K};M=defaultdict(lambda:defaultdict(Counter));examples={};cost=Counter();trials={k:Counter() for k in K};sel=j(home/'selection_before_blind.json');rs=j(r/'exit.json')
 def inc(s,key,**o):M[s][key].update(o)
 for ph,num in [('practice',rs['waves']),('trial',C['trial_panels']),('blind',C['blind_panels'])]:
  for jw in range(num):
   d=home/f'{jw:03}_{ph}';cn=j(d/'cost.json')['counts'];cost.update(cn);ob,fr,rf=raw(d);used=set();refused=set();logical=Counter()
   assert cn['episodes']==len(fr)+len(rf) and cn['steps']==sum(z[5] for z in fr.values())+sum(z[3] for z in rf.values())
   for k in K:
    load=lambda n:j(d/(k+'_'+n+'.json'));z=dict(np.load(d/(k+'_receipt.npz')));root=z['root'];nat=z['nat'];g=z['g'];assert len(set(root))==len(root) and not set(root)&seen[k] and not set(root)&set(map(int,np.load(P/'warm'/f'{i}{k}.npz')['rt']));seen[k].update(root)
    sl,so,cards,first,onepred,follow,two,nom,played,grade=map(load,['slate','source_facts','competing_before_test','first_answers','one_probe_predictions','followup_before_second_test','two_or_follow_predictions','complete_nominations','executed_before_grade','raw_grade_and_next_learning']);S,T,R=[set(sl[q]) for q in ['s','t','rest']];assert not(S&T or S&R or T&R) and len(S|T|R)==len(root)
    def act(h,a,ref,phases=None):
     c=fr[k,ref['id']];used.add((k,ref['id']));e,obs=ob[k,h];assert e==z['b'][h] and obs['nat']==nat[h];assert (h,root[h],a if a!=4 else nat[h],ref['bit'],ref['steps'])==(c[1],c[2],c[3],c[4],c[5]) and (not phases or c[0] in phases)
     return c
    def ref(h,rid):
     v=rf[k,rid['id']];refused.add((k,rid['id']));assert v==(h,root[h],rid['bit'],rid['steps']);return v[2]
    for s,e in so['s'].items():act(int(s),4,e['4'],['ordinary_source'])
    for h,e in grade['default'].items():act(int(h),4,e['4'])
    for hh,rr in grade['full'].items():
     h=int(hh);assert set(rr)==set('0123') and grade['default'][hh]['4']['id']==rr[str(nat[h])]['id']
     for ac,rec in rr.items():act(h,int(ac),rec)
     ref(h,grade['ref'][hh])
    assert len(nom)==len(sl['tickets'])==len(so['chosen']) and len(set(o['h'] for o in nom))==len(nom) and len(set(o['t'] for o in nom))==len(nom)
    for tk,s,ca,paid,pr,fo,db,row,lab in zip(sl['tickets'],so['chosen'],cards,first,onepred,follow,two,nom,grade['labels']):
     h,t=s['h'],s['t'];assert [h,t] in tk['options'] and h in S and t in T and nat[h]==nat[t]>=0 and g[h]==g[t] and row['h']==lab['h']==h and row['t']==lab['t']==t
     bs=ref(h,s['B']);bt=ref(t,grade['ref'][str(t)]);n=int(nat[h]);gg=int(g[h]);base=act(h,4,s['C'],['ordinary_source']);local=grade['full'][str(h)];foreign=grade['full'][str(t)];assert s['why']!='failure' or not base[4]&gg
     r0,q,rr,dq,other=[ca[p] for p in ['r','q','rq','dq','other']];assert len(set([q,r0,n,other]))==4;menu=ca['choices'];rn=min(1,int(tk['coin'][1]*2));want=max(menu,key=lambda v:(round(v['voi'],11),v['information']));assert want['q']==q and menu[rn]['q']==rr and max(menu,key=lambda v:(v['contrast'],v['information']))['q']==dq
     calc={}
     for a,o in paid['measured'].items():
      a=int(a);v=act(h,a,o,['chosen_probe']);e=(v[4]^base[4])+4*(v[6]==a)+8*(v[7]!=base[7]);assert e==paid['events'][str(a)];calc[a]=e
     second=act(h,other,row['second_fact'],['chosen_probe','second_probe']);assert row['second_event']==(second[4]^base[4])+4*(second[6]==other)+8*(second[7]!=base[7])
     pair=want['rivals'];hit=[v['p'][calc[q]]>0 for v in pair];assert bool(pair and not any(hit))==fo['unexplained_by_pair'] and fo['ask']==bool(fo['remaining_voi']>1e-10 or fo['unexplained_by_pair']);assert db['follow']==(db['both'] if fo['ask'] else pr['active'])
     if pair:assert pair[0]['repair_gain']>0>=pair[1]['repair_gain'] and all(v['root'] in prior[k] and np.isclose(sum(v['p']),1.) for v in pair)
     ysrc=np.array([u(bs,local[str(a)]['bit'],gg)-u(bs,base[4],gg) for a in range(4)]);yt=np.array([u(bt,foreign[str(a)]['bit'],gg)-u(bt,foreign[str(n)]['bit'],gg) for a in range(4)]);assert np.array_equal(ysrc,lab['actual_source']) and np.array_equal(yt,lab['actual_target'])
     srcacts=row['source'];tacts=row['target'];allpr=pr|db;sr={};tr={};maybe=(ysrc[r0]>0)
     inc('inquiry',ph+'/'+k,n=1,investigated_failure=int(s['why']=='failure'),different_question=int(q!=rr),named_competitors=int(bool(pair)),nonzero_predicted_voi=int(want['voi']>1e-10),unexplained_by_pair=int(fo['unexplained_by_pair']),eliminates_one=int(sum(hit)==1),observed_both=int(sum(hit)==2),follow=int(fo['ask']),from_new_record=int(any(v['root'] in newer[k] for v in pair)),positive_repair=int(maybe),harmful_repair=int(ysrc[r0]<0),local_probe_changed_terminal=int(bool(calc[q]%4)),local_probe_not_delivered=int(not(calc[q]&4)),physical_target_opportunity=int(max(yt)>0))
     for name,p in allpr.items():
      s0,tt,p0,link=[np.array(p[x]) for x in ['S','T','P','link']];assert all(np.allclose(b0.sum(1),1,atol=5e-6) and b0.min()>=-1e-8 for b0 in [s0,tt,p0,link]);assert np.allclose(tt,p0+p['lam']*(link-p0));a0=r0 if s0[r0]@VAL>0 else n;assert a0==srcacts[name] and pick(tt@VAL,n)==tacts[name] and p['adjusted']==(p['alternate'] if p['pred']+p['adjust']>0 else n) and p['adjusted']==tacts['cal_'+name]
      act(h,a0,played['source'][str(h)][str(a0)],['ordinary_source','actual_nominated']);sr[name]=float(np.sum((s0[r0]-np.eye(5)[ysrc[r0]+2])**2));tr[name]=float(np.sum((tt-np.eye(5)[yt+2])**2,axis=1).mean())
      inc('source',ph+'/'+k+'/'+name,n=1,net=int(ysrc[a0]),help=int(ysrc[a0]>0),harm=int(ysrc[a0]<0),positive=int(maybe),attained=int(maybe and a0==r0),issued_repair=int(a0==r0),loss=sr[name],expected=float(s0[r0]@VAL),actual=int(ysrc[r0]))
      inc('forecast',ph+'/'+k+'/'+name,n=1,loss=tr[name],lam=float(p['lam']),selected_pred=p['pred'],selected_actual=int(yt[p['alternate']]),adjusted_prediction=p['pred']+p['adjust'])
     allscores={}
     for name,a0 in tacts.items():
      v=act(t,a0,played['target'][str(t)][str(a0)],['actual_nominated']);assert v[4]==foreign[str(a0)]['bit'];gain=int(yt[a0]);allscores[name]=gain;inc('future',ph+'/'+k+'/'+name,n=1,net=gain,help=int(gain>0),harm=int(gain<0),changed=int(n!=a0),possible=int(max(yt)>0),attained=int(gain>0 and gain==max(yt)))
     if ph=='trial':trials[k].update(allscores)
     if ph=='blind':assert tacts['selected']==tacts[sel['selected'][k]]
     for nm,ctl in [('active','none'),('active','random'),('active','terminal'),('active','misbound'),('active','ind'),('both','active'),('follow','active')]:
      for site,ac,trut,loss in [('source',srcacts,ysrc,sr),('future',tacts,yt,tr)]:
       diff=int(trut[ac[nm]]-trut[ac[ctl]]);delta=loss[ctl]-loss[nm];inc('paired',ph+'/'+k+'/'+site+'/'+nm+':'+ctl,n=1,gain=delta,help=int(diff>0),harm=int(diff<0),change=int(ac[nm]!=ac[ctl]),net=diff,pred_changed=int(abs(delta)>1e-8))
       if ph=='blind' and nm=='active' and ctl=='none' and diff:
        tag=site+'/'+k+('/help' if diff>0 else '/harm')
        if tag not in examples:examples[tag]=dict(source=i,panel=jw,roots=[int(root[h]),int(root[t])],probe=q,reserved=r0,default=n,observed_event=calc[q],answers=ysrc.tolist(),target=yt.tolist(),choices=[ac[ctl],ac[nm]],change=diff,rivals=pair)
     for nm,ct in [('cal_active','active'),('cal_active','cal_none'),('cal_active','cal_ind'),('cal_active','cal_random'),('cal_active','old398'),('active','old398')]:
      dx=allscores[nm]-allscores[ct];inc('decision',ph+'/'+k+'/'+nm+':'+ct,n=1,change=int(tacts[nm]!=tacts[ct]),net=dx,help=int(dx>0),harm=int(dx<0))
     for role,aa in [('active',[q]),('random',[rr]),('contrast',[dq]),('both',[q,other]),('follow',[q,other] if fo['ask'] else [q])]:
      logical[k+'/'+role+'/probes']+=len(aa);logical[k+'/'+role+'/probe_steps']+=sum(local[str(a)]['steps'] for a in aa)
    assert {h:int(cnt) for h,cnt in grade['scores'].items()}=={n:sum(c['actual_target'][a['target'][n]] for c,a in zip(grade['labels'],nom)) for n in grade['scores']}
    if ph=='practice':
     for v,nov in grade['novel'].items():
      rt=int(root[int(v)]);prior[k].add(rt)
      if nov:newer[k].add(rt)
     inc('novel',k,complete=len(grade['novel']),new=sum(grade['novel'].values()))
   assert used==set(fr) and refused==set(rf) and all(v==cn[n] for n,v in logical.items())
 assert all(trials[k]==sel['utility'][k] and sel['selected'][k]==max(sel['available'],key=trials[k].get) for k in K)
 return dict(id=i,metrics={s:dict(v) for s,v in M.items()},examples=examples,cost=cost,selection=sel['selected'])
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);r=P/p.parse_args().run;ex=j(r/'exit.json');assert ex['complete'];C=j(r/'start.json')['cfg'];o=r/'readout';o.mkdir();M=defaultdict(lambda:defaultdict(Counter));cs=Counter();ee={};sel={}
 with ProcessPoolExecutor(max_workers=min(6,len(C['sources']))) as pool:
  for a in pool.map(one,[(i,r,C) for i in C['sources']]):
   put(o/(str(a['id'])+'.json'),a);cs.update(a['cost']);sel[a['id']]=a['selection'];ee.update({k:v for k,v in a['examples'].items() if k not in ee})
   for group,rs in a['metrics'].items():
    for k,c in rs.items():M[group][k].update(c)
 s=Counter()
 for c in ex['cost'].values():s.update(c)
 assert s==cs;put(o/'all.json',dict(metrics=M,examples=ee,cost=cs,selection=sel,sources=C['sources']));print(len(sel),cs['episodes'],cs['steps'])
if __name__=='__main__':main()

