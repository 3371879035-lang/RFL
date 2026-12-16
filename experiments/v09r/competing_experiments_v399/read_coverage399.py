from prepare399 import P,j,write
from pathlib import Path
from collections import Counter,defaultdict
import argparse,gzip,json
def u(b,y,g):return -1 if b&~y else int(bool(y&~b&g))
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);r=P/p.parse_args().run;ex=j(r/'exit.json');assert ex['complete'];sc=j(r/'start.json');orig=Path(sc['parent']);M=defaultdict(Counter);examples={};cfg=sc['cfg']
 for i in cfg['sources']:
  home=r/str(i);rows=j(home/'receivers.json');fresh={};old={};study={};used=set()
  for line in gzip.open(home/'additional_paths.jsonl.gz','rt',encoding='utf8'):
   it=json.loads(line);sid,k,pan,h,rt,bad,t,a,y,tr,req,did=it;assert sid not in fresh and req[5]==bad and did==[x[2] for x in tr] and all(req[ix]==(a if ix==t else tr[ix][1]) for ix in range(6,len(tr)));fresh[sid]=it
  for pan in range(cfg['blind_waves']):
   d=orig/str(i)/f'{pan:03}_blind'
   for line in gzip.open(d/'actual.jsonl.gz','rt',encoding='utf8'):
    it=json.loads(line)
    if it[0]=='finish':old[pan,it[2],it[1]]=it
   for k in ('U','T'):
    get=lambda c:j(d/(k+'_'+c+'.json'));po=get('pool');ss=get('settled')['cases'];act=get('actual_target_actions');cards=get('hypotheses_before_cross')['tickets']
    for s,v,ac in zip(cards,ss,act,strict=True):study[pan,k,s['t']]=(po['g'][s['t']],v,ac)
  for row in rows:
   pan=row['panel'];k=row['k'];h=row['h'];rt=row['root'];bg=row['ref'];g,v,ac=study.pop((pan,k,h));assert bg==v['target_ref']['bit'];ori=old[pan,k,ac['keep']['id']];e0,tr0,req0,did0=ori[8]['z'],ori[9],ori[10],ori[11];assert row['ordinary']==e0 and row['t5']==ori[5];base=u(bg,e0,g)
   assert [(t,a) for t,a,_,_,_ in row['grid']]==[(t,a) for t in range(6,len(tr0)) for a in range(4)];hi=0;tim=0;paid=max([0,v['target_scores']['literal']]+[u(bg,rec['z'],g)-base for rec in v['extra_tested'].values()]);lo=0;posit=[]
   for t,a,kind,rid,dy in row['grid']:
    if kind=='new':
     assert rid not in used;used.add(rid);sid,kk,jw,hn,root,bad,tm,asked,end,tr,req,did=fresh[rid];assert [kk,jw,hn,root,bad,tm,asked]==[k,pan,h,rt,row['t5'],t,a];M[k].update(new_paths=1,new_steps=len(tr))
    else:
     z=old[pan,k,rid];assert [z[3],z[4],z[5]]==[h,rt,row['t5']];assert kind=='ordinary' and a==tr0[t][1] and z[6]==-1 or kind=='existing' and z[6:8]==[t,a];end,tr,req,did=z[8]['z'],z[9],z[10],z[11];M[k].update({kind+'_reuses':1})
    assert tr[:t]==tr0[:t] and tr[t][:2]==tr0[t][:2] and req[:t]==req0[:t] and did[:t]==did0[:t] and dy==u(bg,end,g)-base
    if dy>0:posit.append([t,a,dy,did[t]])
    hi=max(hi,dy);lo=min(lo,dy)
    if row['nominated_time']==t:tim=max(tim,dy)
   assert [paid,tim,hi,posit]==[row['old_paid'],row['same_time'],row['any_later'],row['positive']];M[k].update(n=1,nominated_time_positive=int(tim>0),old_paid_positive=int(paid>0),any_later_positive=int(hi>0),newly_exposed=int(paid==0 and hi>0),other_time_only=int(tim==0 and hi>0),any_later_harm=int(lo<0),any_later_difference=int(lo<0 or hi>0),old_paid_upper=paid,nominated_time_upper=tim,any_later_upper=hi)
  assert not study and used==set(fresh)
 assert dict(M)==ex['metrics'];write(r/'stored_read.json',dict(exact_match=True,counts=dict(M),new_training=0,new_native_during_read=0));print(dict(M))
if __name__=='__main__':main()
