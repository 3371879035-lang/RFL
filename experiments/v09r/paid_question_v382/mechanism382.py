"""Holding the candidate menu and free behavior fixed, what does correcting an expected value of asking actually change?
Post-seal measurement on fresh held routes only; none of these extra masks is admitted or available to learners."""
from pathlib import Path
from collections import Counter
import os,sys,json,argparse,numpy as np
E=Path(__file__).resolve().parent
def js(p):return json.loads(p.read_bytes())
def dump(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def one(root,i,k,cfg):
    out=Counter();examples={};same={};t=k+'_';d0=root/str(i);kept=js(d0/'adopt.json')[t+'active']
    for j in range(cfg['blind_panels']):
        d=d0/f'{j:03}_blind'
        with np.load(d/'before.npz') as b,np.load(d/'before_new_read.npz') as h,np.load(d/'issued_before_successor.npz') as u,np.load(d/'observed.npz') as z,np.load(d/'measurement_notice.npz') as m,np.load(d/'reached_issued.npz') as l:
            goals=b['goal'];order=h['order'];eligible=~b[t+'loc_q'];ids=order[eligible[order]];gate=h[t+'ask'];cuts=h[t+'cs'];plain=h[t+'free'];s=m['notice']-3;ar=np.arange(len(s));real=plain.copy();real[ids]=cuts[ids,s[ids]]
            y=z[t+'y'];bl=y[ar,plain];obs=y[ar,real];change=obs-bl;prior=h[t+'prior'];pred=h[t+'expected'];score0=prior[:,0]-np.maximum(0,prior[:,1]);score1=pred[:,0]-np.maximum(0,pred[:,1]);naive=np.zeros(len(s),bool);rankonly=naive.copy()
            for v in range(0,len(ids),cfg['slate']):
                part=ids[v:v+cfg['slate']];ord0=part[np.argsort(-score0[part],kind='stable')];naive[ord0[score0[ord0]>cfg['price']][:len(part)//2]]=True;rankonly[ord0[:gate[part].sum()]]=True
            assert gate.sum()==rankonly.sum()
            assert np.all(y[ids]>=-1)
            pseudo=h[t+'ps'][ids];simbase=(pseudo*y[ids[:,None],cuts[ids]]).sum(1);e_real=obs[ids]-y[ids,h[t+'c0'][ids]];e_fake=simbase-y[ids,h[t+'c0'][ids]]
            out.update(unread=len(ids),any_program_can_change_y=int((np.ptp(y[ids],axis=1)>0).sum()),overruled_not_buy=int((naive&~gate).sum()),overruled_buy=int((~naive&gate).sum()),rank_reassigned=int((rankonly&~gate).sum()),pred0_real_se=float(((prior[ids,0]-e_real)**2).sum()),pred1_real_se=float(((pred[ids,0]-e_real)**2).sum()),pred0_fake_se=float(((prior[ids,1]-e_fake)**2).sum()),pred1_fake_se=float(((pred[ids,1]-e_fake)**2).sum()))
            core=h[t+'core']
            for v in ids:
                key=np.ascontiguousarray(np.r_[core[v],1 if goals[v]==1 else -1],dtype=np.float32).tobytes()
                same.setdefault(key,[]).append((s[v],y[v,cuts[v]].copy(),bool(gate[v])))
            concrete=[]
            for c in (plain,real):
                early=h[t+'early'].copy()^(c==2);late=np.full(len(c),-99,int)
                for f in (0,1):
                    pre=t+str(f)+'_';at=l[pre+'ids'];ix=np.flatnonzero(eligible[at]&((c[at]==2)==bool(f)));hh=at[ix]
                    if not len(ix):continue
                    nat=l[pre+'natural'][ix];reply=l[pre+'response'][ix];code=np.where(c[hh]==0,nat,reply);late[hh]=np.where(code==0,l[pre+'obs'][ix,9],code-1)
                assert (late[ids]>=0).all();concrete.append((early,late))
            ed=concrete[0][0]!=concrete[1][0];ld=~ed&(concrete[0][1]!=concrete[1][1])
            for role,mask in [('learned',gate),('internal_only',naive),('internal_same_number',rankonly),('random_same_number',h[t+'random_ask'])]:
                q=mask;delta=int(change[q].sum());assert not np.any(q&~eligible)
                out.update({role+'_n':int(q.sum()),role+'_gross_vs_free':delta,role+'_ticks_vs_free':40*delta-int(q.sum()),role+'_better':int((change[q]>0).sum()),role+'_worse':int((change[q]<0).sum()),role+'_early_change':int(ed[q].sum()),role+'_late_only_change':int(ld[q].sum()),role+'_same_actions':int((~ed[q]&~ld[q]).sum()),role+'_all_y_equal':int((np.ptp(y[q],axis=1)==0).sum())})
            for kind,sel in [('effect_up',gate&(change>0)),('effect_down',gate&(change<0)),('newly_asked',gate&~naive&(ed|ld)),('avoided_harm',~gate&naive&(change<0))]:
                hx=np.flatnonzero(sel)
                if len(hx) and kind not in examples:
                    v=int(hx[0]);hist=h[t+'history'][v];examples[kind]=dict(source=i,origin=k,root=int(b['root'][v]),trial_adopted=kept,goal=int(goals[v]),public_goal_evidence_count=int(round(np.expm1(4*hist[0]))),opposite_outcomes_by_program=hist[4:].astype(int).tolist(),public_work_announcement=int(s[v]+3),internal_read_advantage=float(score0[v]),feedback_calibrated_read_advantage=float(score1[v]),operating_query=bool(gate[v]),program_on_free=int(plain[v]),program_on_actual=int(real[v]),early_choice_free_actual=[int(vv[0][v]) for vv in concrete],reached_late_action_free_actual=[int(vv[1][v]) for vv in concrete],signed_consequences=y[v].tolist(),endpoint_bits=z[t+'z'][v].tolist())
    # Each alternative uses a REAL answer from ANOTHER case of this exact presignal state;
    # take the exact average over peers, preserving observed symbol frequencies, not the fitted p(s|x).
    for seq in same.values():
        n=len(seq)
        if n<2:continue
        sy=np.array([int(r[0]) for r in seq]);rows=np.stack([r[1] for r in seq]);bought=np.array([r[2] for r in seq])
        freq=np.bincount(sy,minlength=5);real=rows[np.arange(n),sy];borrow=(rows@freq-real)/(n-1);diff=real-borrow
        out.update(peer_supported=n,peer_multisymbol=int(n if (freq>0).sum()>1 else 0),peer_asked=int(bought.sum()),own_minus_other_same_state=float(diff.sum()),own_minus_other_same_state_on_asked=float(diff[bought].sum()),own_minus_other_same_state_on_not_asked=float(diff[~bought].sum()))
    return dict(cost=out,examples=examples)
def run(root):
    cfg=js(root/'start.json')['cfg'];assert js(root/('completion_after_pause.json' if root.name=='run1' else 'exit.json'))['complete'];total={};sources={};out=root/'mechanism';out.mkdir()
    for k in ('U','T'):
        co=Counter();sources[k]={}
        for i in cfg['sources']:
            s=one(root,i,k,cfg);sources[k][i]=s;co.update(s['cost'])
        total[k]=co
    dump(out/'result.json',dict(total=total,sources=sources,note='Fixed learned menu and free choices. Internal-only and same-number masks are held measurement analyses, not operating deployments. Gross and ticks here are versus that same free choice, not versus the preceding V381 anchor. Timely / intact goal bit masks and signed effects are stored separately.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='run1');a=p.parse_args();run(E/a.root)
