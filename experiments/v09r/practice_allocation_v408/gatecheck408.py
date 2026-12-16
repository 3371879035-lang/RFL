from pathlib import Path
import sys
from secondary408 import View,issued,j,put,P,np,json,gzip,ProcessPoolExecutor,Counter
from decision408 import Fit,shape
def menu_only(d):
 v={}
 with gzip.open(d/'native.jsonl.gz','rb') as f:
  for line in f:
   if b',"issue_second","allocation",' in line:
    a=json.loads(line);plan=a[4];v[a[0],a[3]]=(plan['repeat'][0],plan['switch'][1])
 return v
def fit(arg):
 run,sec,out,i=arg;blank=[0,0,0];cap=run/'capture'/str(i);v={k:View(i,k) for k in 'UT'}
 with np.load(sec/f'{i}_estimator.npz') as f:w={k:f[k] for k in 'UT'}
 gate={k:Fit(shape()[1]) for k in 'UT'};n=Counter()
 def features(k,cs,a,b):
  h0=[(cs.q,blank)];h1=h0+[(a,blank)];old=lambda H:cs.v[:,1]+cs.phi(H,False)@w[k]
  return cs.dphi(blank,a,blank,b,old(h0),old(h1),False)
 for d in sorted(cap.glob('*_trial')):
  ctx,first,questions=issued(d);card=j(d/'cards.json')
  for k in 'UT':
   rows=[];v[k].read(card[k])
   for r in j(d/(k+'_cases.json')):
    if 'q' not in r:continue
    ky=k,r['h'];opts,q=questions[ky];cs=v[k].case(first[ky],ctx[ky][1],opts,q);a=r['aa']['full'];b=r['alt']['full']
    tr=features(k,cs,a,b);label=r['credit']['full'];rows.append((tr[None,:],np.array([label]),np.ones(1)));n[k]+=1
   gate[k].update(rows)
 with (out/f'{i}_gate.npz').open('xb') as f:np.savez_compressed(f,**{k:g.w for k,g in gate.items()})
 picks={}
 for d in sorted(cap.glob('*_blind')):
  ctx,first,questions=issued(d);menu=menu_only(d);card=j(d/'cards.json');picks[d.name]={}
  for k in 'UT':
   v[k].read(card[k]);picks[d.name][k]={}
   for (tr,h),(opts,q) in questions.items():
    if tr!=k:continue
    ky=(k,h);a,b=menu[ky];cs=v[k].case(first[ky],ctx[ky][1],opts,q);z=float(features(k,cs,a,b)@gate[k].w)
    picks[d.name][k][str(h)]=[ctx[ky][0],a,b,z,bool(z>=0)]
 put(out/f'{i}_issued.json',dict(n=n,choices=picks));return i
def main():
 run=P/sys.argv[1];sec=P/sys.argv[2];out=P/sys.argv[3];ids=j(run/'start.json')['sources']
 if sys.argv[4]=='issue':
  out.mkdir()
  with ProcessPoolExecutor(min(8,len(ids))) as ex:assert list(ex.map(fit,[(run,sec,out,i) for i in ids]))==ids
  return
 assert sys.argv[4]=='score';cc=Counter();sources=[]
 for i in ids:
  cap=run/'capture'/str(i);rows=j(out/f'{i}_issued.json')['choices'];t=Counter()
  for nm,by in rows.items():
   for k in 'UT':
    for r in j(cap/nm/(k+'_cases.json')):
     if 'q' not in r:continue
     rt,a,b,z,mask=by[k][str(r['h'])];assert (rt,a,b)==(r['rt'],r['aa']['full'],r['alt']['full'])
     d=np.array([[q['y'][str(j)][1] for j in range(4)] for q in r['future']]);Y=d.mean(0)
     u=lambda role:Y[r['keep'][role]] if r['keep'][role]!=-1 else 0.
     R,S=u('repeat'),u('switch');M=R if mask else S;full=u('adaptive');diff=full-M;delta=R-S
     sample='any_mean_positive' if Y.max()>0 else 'any_pos_but_no_pos_mean' if d.max()>0 else 'some_negative_never_positive' if d.min()<0 else 'all_zero'
     t[sample]+=1
     if sample=='all_zero':
      t['state_moves_despite_all_zero']+=int(any(e[0]==3 for tmp in r['future'] for e in tmp['y'].values()))
     t['n']+=1;t['masked_sum']+=M;t['full_sum']+=full;t['delta_sum']+=diff;t['changed_decision']+=int(mask!=(r['plan']['adaptive'][0]==r['plan']['adaptive'][1]));t['full_win']+=int(diff>0);t['full_loss']+=int(diff<0);t['full_tie']+=int(diff==0);t['mask_repeat']+=int(mask);t['mask_decisive_correct']+=int(delta!=0 and M==max(R,S))
  sources.append(dict(i=i,counts=t));cc.update(t)
 put(out/'results.json',dict(all=cc,source=sources));print(json.dumps(cc))
if __name__=='__main__':main()

