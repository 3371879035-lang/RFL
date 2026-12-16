"""Replay each actually chosen public stream without exposing the other successor to the controller.
Identical early information (within source, history, fee and frozen model), same
early program, same reached nominal and same natural response: does a different
second observation ever lead to a different late request? This is behavior
evidence; it is neither a new rollout nor a causal benefit over all early policies.
"""
from pathlib import Path
import os,sys,json,gzip,argparse
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from policy381 import TemporalPolicy,np
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
E=Path(__file__).resolve().parent
def nz(p):
    with np.load(p) as f:return dict(f)
def rd(p):return json.loads(p.read_bytes())
def worker(arg):
    r,i=arg;src=r/str(i);cfg=rd(r/'start.json')['cfg'];variants=('candidate','used');models={(k,a):TemporalPolicy(src,k,a) for k in ('U','T') for a in ('ordinary','pooled','rfl')};groups=defaultdict(lambda:defaultdict(list));counts=defaultdict(Counter);examples={}
    for j in range(cfg['blind_panels']):
        d=src/f'{j:03}_blind';pre=nz(d/'before.npz');e=nz(d/'early_commit.npz');l=nz(d/'late_commit.npz');z=nz(d/'observed.npz');g=pre['goal'];rr=np.arange(len(g))
        traces={}
        with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                ix,ee,a,v,path=json.loads(line);traces[ix,ee,a]=(v,len(path))
        for (k,ar),policy in models.items():
            t=k+'_';core=e[t+'core'];es=e[t+'early'];zp=z[t+'parent_z_steps'][:,0]
            for nm in variants:
                plan=policy.begin(core,g,candidate=(nm=='candidate'));ch=plan['command'];pk=t+ar;assert np.array_equal(ch,e[pk+('_choice' if nm=='candidate' else '_used')])
                swap=ch==2;ob=np.where(swap[:,None],l[t+'1_obs'],l[t+'0_obs']);nat=np.where(swap,l[t+'1_natural'],l[t+'0_natural']);fc=np.where(swap[:,None,None],l[t+'1_local'],l[t+'0_local'])
                a=policy.respond(plan,ob,nat,fc);raw=np.array([traces[int(h),int(c),int(v)] for h,c,v in zip(rr,plan['early_offer'],a)]);assert np.array_equal(raw,z[pk+'_'+nm])
                expected=np.where(ch==0,l[t+'0_natural'],np.where(swap,l[t+'1_'+ar+'_response'],l[t+'0_'+ar+'_response']))
                assert np.array_equal(a,expected);name=pk+'_'+nm;counts[name].update(accepted_streams=len(g),nonparent_commands=int((ch!=0).sum()))
                for h in rr[ch!=0]:
                    key=(np.ascontiguousarray(core[h]).tobytes(),int(g[h]),int(ch[h]),int(ob[h,9]),int(nat[h]));groups[name][key].append((tuple(int(q) for q in ob[h]),int(a[h]),int(pre['root'][h]),int(zp[h]),int(raw[h,0])))
    for name,dd in groups.items():
        co=counts[name]
        for key,books in dd.items():
            if len(books)<2:continue
            co['repeated_early_groups']+=1;obs=set(v[0] for v in books);aa=Counter(v[1] for v in books);multi=len(obs)>1;multia=len(aa)>1;co['different_observation_groups']+=int(multi)
            if multia:
                assert multi
                co.update(action_switch_groups=1,streams_in_switch_groups=len(books),min_unimitated=len(books)-max(aa.values()))
                if name not in examples:
                    first=books[0];other=next(v for v in books if v[1]!=first[1]);examples[name]=dict(source=i,goal=key[1],choice=key[2],same_nominal=key[3],same_natural=key[4],case1=first,case2=other)
    return i,dict(counts),examples
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);r=E/ap.parse_args().root;assert (r/'report/summary.json').is_file();ids=rd(r/'start.json')['cfg']['sources'];tot=defaultdict(Counter);by={};ex={}
    with ProcessPoolExecutor(max_workers=len(ids)) as p:
        for i,co,s in p.map(worker,[(r,i) for i in ids]):
            for k,v in co.items():tot[k].update(v)
            by[i]=co;ex[i]=s
    with (r/'report/one_stream.json').open('x',encoding='utf8') as f:json.dump(dict(counts=dict(tot),by_source=by,examples=ex),f,indent=2);f.write('\n')
if __name__=='__main__':main()
