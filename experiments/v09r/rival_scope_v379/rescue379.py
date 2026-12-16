"""Which parent goal misses could actually be repaired at this decision time? Uses real full-menu routes only."""
from read379 import *
def run_src(args):
    base,i=args;wd=base/str(i);cfg=rd(base/'start.json')['cfg'];counts=defaultdict(Counter);examples={}
    for panel in range(cfg['blind_panels']):
        d=wd/f'{panel:03}_blind';s=nz(d/'issued.npz');raw=nz(d/'observed.npz');early=nz(d/'early.npz')
        with np.load(d/'before.npz') as f:roots=f['root'];g=f['goal']
        paths={}
        with gzip.open(d/'routes.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                typ,l,e,a,z,p=json.loads(line);assert typ=='audit';paths[l,e,a]=p
        for k in K:
            t=k+'_';e=early[t+'early'];menu=raw[t+'menu'];b=s[t+'b'];r=s[t+'r'];parent=s[t+'parent'];cand=s[t+'cmd_failure_duel_joined'];deployed=s[t+'cmd_failure_duel'];n=len(g);ii=np.arange(n)
            F=(menu[ii,parent]&g)==0;prob=s[t+'pF'];cc=counts[k+'/all'];cc.update(eligible=n,F=int(F.sum()))
            for l in np.flatnonzero(F):
                p=parent[l];zp=menu[l,p];gg=g[l];acts=np.r_[0,b[l],r[l]].astype(int);zs=menu[l,acts];assert len(set(acts))==4
                has=(zs&gg)!=0;safe=has&((zp&~zs)==0);good=acts[safe];safe_rivals=np.isin(r[l],good);aa=[paths[l,int(e[l]),ac] for ac in acts]
                if len(good):cat='safe_goal_repair'
                elif has.any():cat='goal_repair_only_with_other_loss'
                elif np.any(zs!=zp):cat='changed_terminal_other_bit_only'
                elif any(a!=aa[0] for a in aa[1:]):cat='different_actions_same_terminal'
                else:cat='all_executions_identical'
                cc[cat]+=1;cc['any_goal_repair']+=int(has.any());cc['safe_rival_available']+=int(safe_rivals.any());cc['safe_rival_unique']+=int(safe_rivals.sum()==1);cc['safe_rival_both']+=int(safe_rivals.all());cc['safe_only_outside_two_rivals']+=int(len(good)>0 and not safe_rivals.any())
                cc['candidate_captures_safe_rival']+=int(cand[l] in good and cand[l] in r[l]);cc['kept_captures_safe_rival']+=int(deployed[l] in good and deployed[l] in r[l])
                band=min(3,int(prob[l]*4));counts[k+'/risk_quarter_'+str(band)].update(actual_parent_misses=1,real_safe_goal_repair=int(len(good)>0))
                key=k+'/'+cat
                if key not in examples:examples[key]=dict(source=i,panel=panel,root=int(roots[l]),parent=int(p),goal=int(gg),requests=acts.tolist(),results=zs.tolist(),real_actions=aa)
    return i,dict(counts),examples
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',default='run1');args=ap.parse_args();r=E/args.root;done=rd(r/'exit.json');cfg=rd(r/'start.json')['cfg'];assert done['complete']
    with ProcessPoolExecutor(max_workers=min(8,len(cfg['sources']))) as p:rows=list(p.map(run_src,[(r,i) for i in cfg['sources']]))
    tot=defaultdict(Counter);by={};ex={}
    for i,cn,eg in rows:
        for k,v in cn.items():tot[k].update(v)
        by[i]=cn;ex[i]=eg
    for k in K:
        c=tot[k+'/all'];assert sum(c[key] for key in ('safe_goal_repair','goal_repair_only_with_other_loss','changed_terminal_other_bit_only','different_actions_same_terminal','all_executions_identical'))==c['F']
    save(r/'report/rescue.json',dict(note='Safe repair means restoring the actual failed target without losing a previously retained bit of the parent, not a redefinition of the original ordinal utility against KEEP. All four canonical late requests on same early prefix were physically tried. No conclusion about earlier decisions or arbitrary future policy sequences.',counts=dict(tot),sources=by,examples=ex))
if __name__=='__main__':main()
