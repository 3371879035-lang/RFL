"""Post-read diagnostic; not a new trained or admitted candidate.
On the actual held set, a controller seeing the exact same t1 tensor cannot
distinguish the future roots. Compare per-row hindsight to a single command
per equal public tensor, for the learned fixed downstream reactions only.
"""
from pathlib import Path
import json,argparse
from collections import defaultdict,Counter
import numpy as np
E=Path(__file__).resolve().parent;AR=('ordinary','pooled','rfl')
def rd(p):return json.loads(p.read_bytes())
def nz(p):
    with np.load(p) as f:return dict(f)
def val(zp,z,g):return np.where(zp&~z,-1,(~zp&z&g)!=0).astype(int)
def ky(row,g):return np.ascontiguousarray(np.r_[row,1. if g==1 else -1.],np.float32).tobytes()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);r=E/ap.parse_args().root;cfg=rd(r/'start.json')['cfg'];wf=rd(r/'exit.json')['waves']['practice'];prior=rd(r/'report/summary.json')['metrics'];tot=defaultdict(Counter);by={};ex={}
    for i in cfg['sources']:
        w=r/str(i);cc=defaultdict(Counter);examples={}
        for k in ('U','T'):
            t=k+'_';practice={ar:defaultdict(lambda:np.zeros(4,int)) for ar in AR};held={ar:defaultdict(list) for ar in AR}
            for j in range(wf):
                d=w/f'{j:03}_practice';f=nz(d/'before.npz');e=nz(d/'early_commit.npz');z=nz(d/'observed.npz');s=e['sel'];g=f['goal'][s];p=z[t+'parent_z_steps'][s,0];keys=[ky(x,y) for x,y in zip(e[t+'core'][s],g)]
                for ar in AR:
                    a=z[t+ar+'_pair'];u=np.c_[np.zeros(len(s),int),val(p,a[:,0,0],g),val(p,a[:,1,0],g),np.ones(len(s),int)]
                    for key,row in zip(keys,u):practice[ar][key]+=row
            for j in range(cfg['blind_panels']):
                d=w/f'{j:03}_blind';b=nz(d/'before.npz');e=nz(d/'early_commit.npz');z=nz(d/'observed.npz');g=b['goal'];p=z[t+'parent_z_steps'][:,0];keys=[ky(x,y) for x,y in zip(e[t+'core'],g)]
                for ar in AR:
                    pre=t+ar;u=np.c_[np.zeros(len(g),int),val(p,z[pre+'_branch0'][:,0],g),val(p,z[pre+'_branch1'][:,0],g)]
                    for key,row,choice,rt,v in zip(keys,u,e[pre+'_choice'],b['root'],g):held[ar][key].append((row,int(choice),int(rt),int(v)))
            for ar in AR:
                pre=t+ar;out=cc[pre]
                for tag,vals in held[ar].items():
                    mat=np.vstack([v[0] for v in vals]);a=vals[0][1];assert all(v[1]==a for v in vals);n=len(mat);m=int(mat.max(1).sum());s=mat.sum(0);c=int(s.max());actual=int(s[a]);assert m>=c>=actual
                    record=Counter(rows=n,states=1,per_case_hindsight=m,one_command_per_state=c,candidate_net=actual,conflict_gap=m-c,headroom_on_measured_set=c-actual)
                    out.update(record)
                    if n>=2:cc[pre+'_repeat'].update(record)
                    if n>=2 and m>c:
                        out.update(conflicting_groups=1,rows_in_conflicting=n)
                        if pre not in examples:
                            for ix,(row,_,rt,g) in enumerate(vals):
                                alt=next((v for v in vals[ix+1:] if not np.any((row==row.max())&(v[0]==v[0].max()))),None)
                                if alt is not None:
                                    examples[pre]=dict(source=i,goal=g,same_early_neural_command=a,root1=rt,outcomes1=row.tolist(),root2=alt[2],outcomes2=alt[0].tolist());break
                    h=practice[ar].get(tag)
                    if h is not None:
                        # This direct-memory diagnostic uses only previously paid training labels for the choice;
                        # answer is obtained from the already measured branch table, not a new prospective deployment.
                        b=int(h[:3].argmax());out.update(past_seen_rows=n,past_seen_states=1,past_only_net=int(s[b]),neural_on_seen=int(s[a]),seen_state_retrospective_ceiling=c)
                        if h[-1]>=2:out.update(past_repeat_rows=n,past_repeat_net=int(s[b]),neural_on_repeat=int(s[a]))
                    else:out.update(past_unseen_rows=n,neural_on_unseen=int(s[a]))
                assert out['candidate_net']==prior[pre+'_candidate']['net'] if len(cfg['sources'])==1 else True
        by[str(i)]=dict(cc);ex[str(i)]=examples
        for key,v in cc.items():tot[key].update(v)
    for k in ('U','T'):
        for ar in AR:
            n=k+'_'+ar
            assert tot[n]['candidate_net']==prior[n+'_candidate']['net'] and tot[n]['per_case_hindsight']==prior[n+'_scope']['available']
    with (r/'report'/'information_bound.json').open('x',encoding='utf8') as f:json.dump(dict(counts=dict(tot),by_source=by,examples=ex,posthoc=True),f,indent=2);f.write('\n')
if __name__=='__main__':main()
