"""Post hoc instrument check: did the changed action actually run? what did one independent repeat show? No fitting or new blind claim."""
from questions446 import BASE,rd,wr,enc,np,json,gzip,Counter,ProcessPoolExecutor,VAL,sg,fullq,effect
from evaluate446 import RootMeans
def ran(p,I,V):return [t[2] for t in p['ctrl'][str(I)]['tr']] != [t[2] for t in p['ctrl'][str(V)]['tr']]
def one(i):
 o=BASE/'blind';x=np.load(o/f'data_{i}.npz');d={k:x[k] for k in ('rt','first','y','route','levels')};x.close();m=len(d['rt']);aug=np.zeros((m,2,4));counts={'same_actions':Counter(),'different_actions':Counter()};states={};n=-1
 with gzip.open(o/f'raw_{i}.jsonl.gz','rb') as fp:
  for s in fp:
   if s.startswith(b'["case"'):_,src=json.loads(s);n+=1;seen={}
   elif s.startswith(b'["branch"'):_,b=json.loads(s);look={}
   elif s.startswith(b'["trial",['+b'24,'):
    _,(_,q,z,c,p)=json.loads(s);look[q]=(p,z)
   elif s.startswith(b'["keep",["paid_innovation",'):
    _,(_,z,c,out)=json.loads(s);I=int(d['first'][n,b,0]);F,fee,v,_=out
    if d['levels'][n,b,9]==0 or I==v or VAL[z]!=0:continue
    p,z0=look[fullq(I,v)];assert z0==z;ex=ran(p,I,v);nm='different_actions' if ex else 'same_actions';seen[b]=(I,v,F,nm);ct=counts[nm];ct['initial_zero']+=1;ct['submitted_differ']+=int(p['ctrl'][str(I)]['sub']!=p['ctrl'][str(v)]['sub']);yy=d['y'][n,b];dd=yy[:,v].astype(int)-yy[:,I].astype(int);hi=all(dd[j::2].mean()>0 for j in (0,1));lo=all(dd[j::2].mean()<0 for j in (0,1))
    if hi and F!=v:ct['stable_better_rejected']+=1
    if lo and F==v:ct['stable_worse_kept']+=1
   elif s.startswith(b'["future",['):
    # Use only the first real future tape for the new read; all remaining tapes only evaluate it.
    if not any(s.startswith(t) for t in (b'["future",[0,220,',b'["future",[1,220,')):continue
    _,(b,t,p)=json.loads(s)
    if b not in seen:continue
    I,v,F,nm=seen[b];ct=counts[nm];assert t==220
    delta=effect(p['ctrl'][str(v)]['bit'],p['ref']['bit'],src['g'])-effect(p['ctrl'][str(I)]['bit'],p['ref']['bit'],src['g'])
    assert delta==int(d['y'][n,b,0,v])-int(d['y'][n,b,0,I])
    c=p['ref']['steps']+sum(len(p['ctrl'][str(k)]['tr']) for k in (I,v));ct['repeat_tapes']+=1;ct['additional_billed_steps']+=c;ct['second_same_action']+=not ran(p,I,v);ct['second_terminal_difference']+=delta!=0
    # Stress-test of blind repetition, not a new proposed learner. Ties retain the original whole decision.
    alt=v if delta>0 else I if delta<0 else F;ct['changed_original_decision']+=int(alt!=F);y=d['y'][n,b,1:].mean(0);dy=y[alt]-y[F];ct['subsequent_better']+=dy>0;ct['subsequent_worse']+=dy<0
    aug[n,b]=[dy,dy*(1-c/128.),c,int(alt!=F)]
 assert n+1==m and all(c['repeat_tapes']==c['initial_zero'] for c in counts.values())
 return d['rt'],counts,aug
def main():
 with ProcessPoolExecutor(4) as pp:rows=list(pp.map(one,range(8)))
 rt=np.concatenate([x[0] for x in rows]);a=np.concatenate([x[2] for x in rows]);S=RootMeans(rt);stats={k:sum((r[1][k] for r in rows),Counter()) for k in ('same_actions','different_actions')};p={k:S.stat(a[...,i]*v) for i,(k,v) in enumerate([('future_per_1000',1000),('128_step_area_per_1000',1000),('extra_steps',1),('changed_fraction',1)])};wr(BASE/'tie_readback.json',dict(scope='Exploratory readback on same V446 holdout, not a new independent study. Only offered innovation route, actually opened, different complete programs and a tied first whole outcome. Executed public actions rather than latent law. Paid first of 48 new complete tapes as an extra whole comparison; the other 47 tapes assess outcomes. Average including no extra trial when ineligible. Follow sign only for this price and discrimination stress test; not the learning algorithm.',groups=stats,mean_effect_vs_stop=p));print(enc(stats));print(enc(p))
if __name__=='__main__':main()

