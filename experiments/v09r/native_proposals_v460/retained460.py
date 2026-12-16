"""Realized changes on the same unseen cases. No oracle grading of unexecuted alternatives."""
from pathlib import Path
import json,sys,numpy as np
def main(field,rep):
    sets=[{} for i in range(3)];cases=[]
    for f in sorted(field.glob('w_*/data_*.npz')):
        with np.load(f) as z:
            if not z.files:continue
            for i,m in enumerate((0,2,4)):
                acts=z['actions'][:,m,1];pg=z['pginfo'][:,m,1];Y=z['future'][:,m,1];F=z['fail'][:,m,1];II=np.arange(len(acts));roots=z['roots'][:,0];sw=z['switch']
                for phase in (0,2):
                    x=acts[:,0,phase,6];b=acts[:,1,phase,6];gain=Y[II,x].sum(-1);sealed=Y[II,b].sum(-1);wide=(x>0)&(pg[II,np.maximum(x-1,0),2]>0)
                    several={'read_changed':x!=b,'read_help':gain>sealed,'read_harm':gain<sealed,'read_help_with_retained_positive_outside_wide':(gain>sealed)&(gain>0)&wide,'read_positive_outside_wide':(gain>0)&wide,'read_negative_outside_wide':(gain<0)&wide}
                    for name,mask in several.items():
                        key=('initial' if phase==0 else 'final')+'_'+name
                        sets[i].setdefault(key,set()).update((int(r),int(s)) for r,s in zip(roots[mask],sw[mask]))
                    if phase==0:
                        for j in np.flatnonzero(several['read_help_with_retained_positive_outside_wide']):
                            cases.append(dict(seed=m//2,file=str(f.relative_to(field)),root=int(roots[j]),regime=int(sw[j]),slot=int(x[j]),seal_slot=int(b[j]),
                                newsum=int(gain[j]),sealsum=int(sealed[j]),compared_to_incumbent_failed_of_32=[int(F[j,x[j]].sum()),int(F[j,0].sum())]))
    r=lambda d:{k:dict(settings=len(v),distinct_A_roots=len({t[0] for t in v})) for k,v in d.items()}
    union={k:set.union(*(s[k] for s in sets)) for k in sets[0]}
    with (rep/'unique_changes.json').open('x',encoding='utf8') as f:json.dump(dict(by_initialization=list(map(r,sets)),union_without_triple_counting=r(union),initial_helped_with_positive_new_wide=cases),f,indent=2)
if __name__=='__main__':main(*[Path(a) for a in sys.argv[1:]])
