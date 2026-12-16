"""Historical counterexamples, not a learned or deployed upper bound."""
from evaluate import *
def main():
    out=E/'archived_alias.json';rows={};cc=defaultdict(Counter);examples={}
    for i in range(8):
        d=D/'run1'/str(i);b=pack(d/'initial_evidence.npz');f=pack(E/'frozen'/f'prefix{i}.npz');rows[i]={}
        for k in ('U','T'):
            t=k+'_';roots=b[t+'root'];ids,first,iv=np.unique(roots,return_index=True,return_inverse=True);eq(ids,f[t+'root']);X=b[t+'x'][first];H=f[t+'prefix'];A=b[t+'a'];Y=np.zeros((len(ids),4),int);Y[iv,A]=b[t+'y'];eq(np.bincount(iv),3);Y0=b[t+'y'];nom=X[:,27:31].argmax(1);assert (A!=nom[iv]).all()
            for cond in ('current','prefix'):
                bags=defaultdict(list)
                for j,v in enumerate(ids):
                    key=X[j].tobytes() if cond=='current' else (X[j].tobytes(),H[j].tobytes());bags[key].append((int(v),Y[j]))
                cnt=digest(bags);cc[t+cond].update(cnt);rows[i][t+cond]=cnt
                for rr in bags.values():
                    rs,yy=zip(*rr);m=np.asarray(yy);ac=np.flatnonzero((m.max(0)>0)&(m.min(0)<0))
                    if len(ac) and t+cond not in examples:
                        a=int(ac[0]);h0,h1=int(np.argmax(m[:,a])),int(np.argmin(m[:,a]));ex=examples[t+cond]=dict(source=i,action=a,positive=rs[h0],negative=rs[h1],all_y=m.tolist());assert h0!=h1
                        l1,l2=np.searchsorted(ids,[rs[h0],rs[h1]]);ex['earlier_public_identical']=bool(np.array_equal(H[l1],H[l2]));ex['current']=X[l1].tolist()
    write(out,dict(summary=cc,sources=rows,examples=examples));print(dict(cc))
if __name__=='__main__':main()
