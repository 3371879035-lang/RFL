"""Does the content of fresh counterevidence (not just having more rows) change the next question?
Fixed slice: first 4 complete epochs, first three transitions. No trial/held results or new simulator. Fixed paid tickets, not retraining the subsequent policy."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[v]='1'
from pathlib import Path
import numpy as np
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from audit385 import E,K,js,save,pack
from history385 import concat
import inquiry385_fixed as iq
def structure(q):return None if q is None else (q['when'],q['marker'])
def describe(q):return None if q is None else dict(condition=[[iq.FN[n],('>' if op else '<='),c] for n,op,c in q['when']],predicted_observable=iq.MN[q['marker']] if q['marker']>=0 else None,anchor=q['anchor'])
def work(i):
    d=E/'run2'/str(i);ini=pack(d/'initial_history.npz');tab={k:Counter() for k in K};examples={k:{} for k in K}
    for k in K:
        arcs=[tuple(ini[k+'_'+v] for v in ('X','A','Y','M','root'))];kt=k+'_group';st=kt+'_';c=tab[k]
        for ep in range(3):
            jj=ep*8;bef=js(d/f'epoch_{jj:03}_before.json')[kt];aft=js(d/f'epoch_{jj:03}_after.json')[kt];fut=js(d/f'epoch_{jj+8:03}_before.json')[kt];valid=js(d/f'epoch_{jj+8:03}_after.json')[kt];fresh=[];logs=[];scope=[]
            for j in range(jj,jj+8):
                p=d/f'{j:03}_practice'
                with np.load(p/'predictions_before_outcomes.npz') as pr,np.load(p/'terminal.npz') as z:
                    s=pr[st+'sel'];fresh.append((pr[k+'_features'][s],pr[st+'a'],z[st+'y'],z[st+'M'],z[st+'ids']));logs.append(z[st+'log_joint']);scope.append(z[st+'scope'])
            h=concat(arcs);now=concat(fresh);logs=np.concatenate(logs);scope=np.concatenate(scope)
            for a in range(4):
                f,n,after=bef[a],fut[a],aft[a];c.update(transitions=1)
                if f is None or n is None:continue
                if structure(f)==structure(n):continue
                c.update(structure_changed=1);a0=now[1]==a;order=np.argsort(now[-1],kind='stable')
                neg=order[a0[order]&(logs[order]<0)&(now[2][order]!=0)];pos=order[a0[order]&(logs[order]>=0)&(now[2][order]!=0)]
                neg=neg[np.argsort(logs[neg],kind='stable')];pos=pos[np.argsort(-logs[pos],kind='stable')]
                m=min(3,len(neg),len(pos));c.update(comparable=int(m>0))
                if not m:continue
                baseline=[z[h[1]==a] for z in h]
                def fit(remove):
                    take=a0.copy();take[remove]=False
                    return iq.discover(tuple(np.concatenate((b,z[take]),0) for b,z in zip(baseline,now)))[a]
                neg,pos=neg[:m],pos[:m];full=fit(np.array([],int));assert structure(full)==structure(n)
                without=fit(neg);control=fit(pos);chneg=structure(without)!=structure(full);chpos=structure(control)!=structure(full)
                c.update(changed_without_counterevidence=int(chneg),changed_without_favorable=int(chpos),equal_count_different_question=int(structure(without)!=structure(control)),only_counterevidence_changes=int(chneg and not chpos),regained_previous_without_negative=int(chneg and structure(without)==structure(f)))
                nxt=valid[a];test=np.asarray(nxt['observed']).sum(1);net=test@iq.CATS;test_n=test.sum(1)
                def annotate(ii):return [dict(root=int(now[-1][x]),value=int(now[2][x]),inside_old=bool(scope[x]),old_log_evidence=float(logs[x]),old_post_marker=bool(now[3][x,f['marker']]) if f['marker']>=0 else None) for x in ii]
                if chneg and not chpos:
                    c.update(selective_following_tested=int(iq.eligible(nxt)));key='later_joint_support' if nxt['log_joint']>0 else 'later_joint_opposition'
                    if key not in examples[k]:examples[k][key]=dict(source=i,origin=k,action=a,epoch_first_wave=jj,removed_per_history=m,previous=describe(f),with_all=describe(n),without_adverse=describe(without),without_favorable=describe(control),adverse_actual=annotate(neg),favorable_actual=annotate(pos),old_epoch_joint=after['log_joint'],next_window_out_in_n=test_n.tolist(),next_window_out_in_signed=net.astype(int).tolist(),next_window_joint=nxt['log_joint'],next_window_y=nxt['log_y'])
            arcs.append(now)
    return dict(source=i,counts=tab,examples=examples)
def main():
    r=E/'run2';dest=r/'first_four_epoch_lineage';dest.mkdir();all={k:Counter() for k in K}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for row in ex.map(work,range(8)):
            save(dest/(str(row['source'])+'.json'),row)
            for k in K:all[k].update(row['counts'][k])
    save(dest/'summary.json',all);print(all,flush=True)
if __name__=='__main__':main()
