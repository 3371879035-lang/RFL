"""Post-hoc information check: can anything ALREADY publicly observed before t1
distinguish failures hidden by the compressed early tensor? No hypothetical
notice reads, unavailable outcomes or root ID are feature inputs."""
from pathlib import Path
import json,gzip,argparse
from collections import defaultdict,Counter
import numpy as np
from information381 import E,rd,nz,val,ky
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);r=E/ap.parse_args().root;cfg=rd(r/'start.json')['cfg'];prior=rd(r/'report/information_bound.json')['counts'];out=defaultdict(Counter);by={}
    for i in cfg['sources']:
        w=r/str(i);loc=defaultdict(Counter);banks=defaultdict(lambda:defaultdict(list))
        for j in range(cfg['blind_panels']):
            d=w/f'{j:03}_blind';b=nz(d/'before.npz');e=nz(d/'early_commit.npz');z=nz(d/'observed.npz');g=b['goal'];t0={}
            with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as f:
                for line in f:
                    h,ee,a,v,path=json.loads(line);pre=path[0];tape=tuple(int(x) for x in pre[0]+pre[1:]);assert pre[0]+[pre[1]]==b['op'][h].tolist()
                    if h in t0:assert t0[h]==tape
                    else:t0[h]=tape
            for k in ('U','T'):
                key=k+'_';zp=z[key+'parent_z_steps'][:,0];u=np.c_[np.zeros(len(g),int),val(zp,z[key+'rfl_branch0'][:,0],g),val(zp,z[key+'rfl_branch1'][:,0],g)]
                for h in range(len(g)):
                    s=ky(e[key+'core'][h],g[h]);own_notice=int(e['paid'][h]) if b[key+'loc_q'][h] else -1
                    variants={'as_seen':s,'current_uncompressed':(s,tuple(b['arr'][h])), 'earlier_observation':(s,t0[h][:-1]),'full_public_prefix':(s,t0[h],tuple(b['arr'][h]),int(b['offer'][h]),own_notice)}
                    for nm,x in variants.items():banks[k+'/'+nm][x].append(u[h])
        for kn,states in banks.items():
            cc=loc[kn];cc['states']=len(states)
            for vals in states.values():
                a=np.vstack(vals);best=int(a.sum(0).max());oracle=int(a.max(1).sum());cc.update(rows=len(a),per_case=oracle,one_command=best,conflict_gap=oracle-best)
                if len(a)>1:cc.update(repeat_rows=len(a),repeat_groups=1)
            out[kn].update(cc)
        by[str(i)]=dict(loc)
    for k in ('U','T'):
        assert out[k+'/as_seen']['one_command']==prior[k+'_rfl']['one_command_per_state']
    with (r/'report'/'visible_prefix.json').open('x',encoding='utf8') as f:json.dump(dict(counts=dict(out),by_source=by,posthoc=True),f,indent=2);f.write('\n')
if __name__=='__main__':main()
