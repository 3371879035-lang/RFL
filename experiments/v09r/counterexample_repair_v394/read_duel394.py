"""Read factual terminal bits/costs and pre-submitted commands independently. Does not execute a simulator or fit weights."""
from pathlib import Path
from collections import Counter,defaultdict
import json,gzip,argparse
E=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,v):
 with p.open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=1)
def val(b,z,g):return -1 if b&~z else int(bool(z&~b&g))
def main():
 import numpy as np
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');w=ap.parse_args().wire;r=E/('duel_wire1' if w else 'duel1');assert read(r/'exit.json')['complete'];c=read(r/'start.json')['cfg'];tt=defaultdict(lambda:defaultdict(Counter));parts={};ex={};ct=Counter()
 for i in c['sources']:
  d0=r/str(i);nat=read(d0/'summary.json');pick=read(d0/'adopt_before_new_tasks.json');per=defaultdict(lambda:defaultdict(Counter))
  def inc(ph,z,**kw):per[ph][z].update(kw);tt[ph][z].update(kw)
  for ph,j in [('practice',n) for n in range(c['train_panels'])]+[('trial',0)]+[('blind',n) for n in range(c['blind_panels'])]:
   d=d0/f'{j:03}_{ph}';p=read(d/'choices_before_ordinary.json');bas=read(d/'ordinary.json');pay=read(d/'paid_before_comparison.json');raw=read(d/'actual_comparisons.json');cost=read(d/'environment_cost.json');tr={};s4={};s5={};used=set()
   with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
    for l in f:
     q=json.loads(l);sid=q[1]
     if q[0]=='send4':s4[sid]=q[2:];continue
     if q[0]=='send5':s5[sid]=q[2:];continue
     _,_,k,h,root,tag,slot,bit,path,sub,did=q;assert sid not in tr and [v[2] for v in path[:len(did)]]==did and p[k][str(h)]['root']==root
     if len(sub)>4:
      k2,h2,r2,t2,s2,cmd4,gen=s4.pop(sid);assert (k,h,root,tag,slot,sub[4])==(k2,h2,r2,t2,s2,cmd4)
     if len(sub)>5:
      cmd4,did4,o5,cmd5=s5.pop(sid);assert (cmd4,did4,cmd5)==(sub[4],did[4],sub[5]) and o5==path[5][0]+[path[5][1]]
     tr[sid]=(k,h,tag,bit,len(path),sub[4] if len(sub)>4 else -1,sub[5] if len(sub)>5 else -1)
   assert not s4 and not s5 and len(tr)==cost['episodes'] and sum(v[4] for v in tr.values())==cost['steps'];ct.update(cost)
   def extract(k,h,tag,q):
    n=q['id'];assert n not in used;used.add(n);assert tr[n]==(k,h,tag,q['bit'],q['steps'],q['req4'],q['req5']);return q['bit']
   with np.load(d/'public_before.npz') as z:
    for k in ('U','T'):
     Y={};pres={};B={};R={};n0=len(bas[k]);gs=z[k+'_g'];sets=defaultdict(set)
     for h,base in enumerate(bas[k]):
      assert p[k][str(h)]['root']==z[k+'_ids'][h];R[h]=extract(k,h,'base',base['old']);B[h]=extract(k,h,'reference',base['B']);pres[h]=val(B[h],R[h],int(gs[h]));assert pres[h]==base['y'] and base['f']==(not bool(R[h]&int(gs[h])));Y[h,-1]=0
     for h,a,dy,ep in raw[k]:
      bt=extract(k,h,'actual/'+str(a),ep);df=val(B[h],bt,int(gs[h]))-pres[h];assert a in p[k][str(h)]['set'] and df==dy and (h,a) not in Y;Y[h,a]=df;sets[h].add(a)
     if ph=='practice':
      seen=set();option_count={s:Counter() for s in ('paired','distributed')};union=set()
      for block in pay[k]:
       h,t,a,b=(block[n] for n in ('same','twin','a','b'));assert h!=t and h not in seen and t not in seen and a!=b and bas[k][h]['f'] and bas[k][t]['f'];seen.update([h,t]);assert set(p[k][str(h)]['set'])==set(p[k][str(t)]['set'])=={a,b}
       for method,other in [('paired',h),('distributed',t)]:
        option_count[method].update((a,b));dd=Y[h,a]-Y[other,b];inc('paid',k+'/'+method,blocks=1,attempts=2,nonzero=int(dd!=0));union.update([(h,a),(other,b)])
      assert set((a,b) for a,b in Y if b>=0)==union and option_count['paired']==option_count['distributed'];continue
     for h in range(n0):
      row=p[k][str(h)];opts=row['set'];assert sets[h]==set(opts);ds=[Y[h,a] for a in opts];dist=len(ds)==2 and ds[0]!=ds[1];rr={};u={};prior=Y[h,row['cmd']['prior']]
      for method in ('prior','paired','distributed'):
       q=k+'/'+method;vv=row['forecast'].get(method,[]);best=opts[vv.index(max(vv))] if vv else -1;assert best==row['rank'][method] and (best if row['edit'] else -1)==row['cmd'][method]
       cmd=row['cmd'][method];d1=Y[h,cmd];rr[method]=int(dist and Y[h,best]==max(ds));u[method]=d1;inc(ph,q,n=1,distinguishable=int(dist),better_rank=rr[method],attempt=int(cmd>=0),selected_change=int(cmd!=row['cmd']['prior']),net_vs_prior=d1-prior,help_vs_prior=int(d1>prior),harm_vs_prior=int(d1<prior),net_vs_base=d1)
       if ph=='blind' and method!='prior':
        du=d1-prior if pick[q] else 0;inc('deployed',q,n=1,net_vs_prior=du,net_vs_base=prior+du,help=int(du>0),harm=int(du<0))
      if ph=='blind':
       inc('comparison',k,n=1,better_rank_only_paired=int(rr['paired']>rr['distributed']),better_rank_only_distributed=int(rr['paired']<rr['distributed']),paired_better=int(u['paired']>u['distributed']),distributed_better=int(u['paired']<u['distributed']),net_paired_minus_distributed=u['paired']-u['distributed'])
       for suf,ok in [('pair_fixes',u['paired']>prior),('pair_hurts',u['paired']<prior)]:
        if ok and k+'/'+suf not in ex:ex[k+'/'+suf]=dict(source=i,panel=j,root=row['root'],goal=int(gs[h]),base=bas[k][h],committed=row,tried={str(a):Y[h,a] for a in opts})
   assert used==set(tr)
  for ph in ('trial','blind','deployed'):
   for k,stats in per[ph].items():
    for m,v in stats.items():assert nat['measured'][ph][k][m]==v
  for k,q in per['trial'].items():
   assert pick[k]==(q['net_vs_prior']>0);inc('adoption',k,accepted=int(pick[k]))
  for key,v in per['paid'].items():assert v['attempts']==nat['measured']['practice'][key]['candidate_attempts'] and v['nonzero']==nat['measured']['practice'][key]['nonzero_contrast'];v['extra_steps']=nat['measured']['practice'][key]['extra_steps'];tt['paid'][key]['extra_steps']+=v['extra_steps']
  parts[str(i)]=dict(per)
 save(r/'paired_readout.json',dict(measured=dict(tt),sources=parts,examples=ex,cost=ct));print('complete',dict(ct))
if __name__=='__main__':main()

