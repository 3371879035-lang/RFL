"""Task-end certificates and history-conditioned inquiry. No environment handles."""
from dataclasses import dataclass
from math import fsum

def branch_bounds(rows, pick_before, remaining, age):
    """Return observable-past event bounds, never an imputed endpoint."""
    z=rows[:age]
    caught=bool(z and z[-1][-2])
    ending=bool(z and z[-1][-1])
    end=caught or ending or age>=remaining
    hit=bool(pick_before or any(u[3] for u in z))
    live=(0,0) if caught else (1,1) if end else (0,1)
    get=(1,1) if hit else (0,0) if end else (0,1)
    return live,get

def intervals(t, age):
    a,b=(branch_bounds(t[k],t["already"],128-t["at"],age) for k in ("A","Q"))
    return tuple((y[0]-x[1],y[1]-x[0]) for x,y in zip(a,b))

def observed_local(t):
    h=min(20,128-t["at"])
    def vals(k):
        rows=t[k][:h]
        return (not rows[-1][-2],t["already"] or any(r[3] for r in rows))
    return tuple(int(b)-int(a) for a,b in zip(vals("A"),vals("Q")))

def evidence_delta(t, age):
    return tuple(a if a==b else None for a,b in intervals(t,age))

def local_candidate(d):
    return 1 in d and -1 not in d

def compile_keys(tapes, ages, mode):
    good=set();bad=set()
    for k,p in tapes.items():
        d=observed_local(p) if mode=="short" else evidence_delta(p,ages[k])
        ctx=tuple(p["ctx"])
        if -1 in d:bad.add(ctx)
        if all(x is not None for x in d) and local_candidate(d):good.add(ctx)
    return good-bad

def portrait(p,age):
    b=[branch_bounds(p[k],p["already"],128-p["at"],age) for k in ("A","Q")]
    height=(128-p["at"]-age)//16
    s=[p[k][:age] for k in ("A","Q")]
    gap=(max(abs(a-b) for a,b in zip(s[0][-1][1:3],s[1][-1][1:3]))//5 if len(s[0])==len(s[1])==age else 0)
    return height,b,gap,int(any(n>=8 for n in p["script"])),int(len(p["script"])>1),p["ctx"][0]

def distance(a,b):
    return (abs(a[0]-b[0]) + 2*sum(x!=y for x,y in zip(a[1],b[1])) + min(3,abs(a[2]-b[2]))
            + (a[3]!=b[3]) + (a[4]!=b[4]) + (a[5]^b[5]).bit_count()*.5)

@dataclass(frozen=True)
class Forecast:
    # Per-requirement chance of witnessing a nonzero / any endpoint certificate.
    signed:tuple
    exact:tuple
    expected_cost:float
    refs:tuple
    focus:int
    @property
    def order(self):
        return (self.signed[self.focus]/self.expected_cost,self.exact[self.focus]/self.expected_cost,
                sum(self.exact)/self.expected_cost)

class History:
    def __init__(self,archive):
        self.records=list(archive);self.table={}
    def add(self,p):
        assert all(a is not None for a in evidence_delta(p,p["age"]))
        self.records.append(p);self.table.clear()
    def training_rows(self,age,look):
        k=age,look
        if k in self.table:return self.table[k]
        rows=[]
        for r in self.records:
            if age>r["age"]:continue
            before=evidence_delta(r,age)
            if all(x is not None for x in before):continue
            h=min(r["age"],age+look)
            after=evidence_delta(r,h)
            charge=sum(len(r[k][age:h]) for k in ("A","Q"))
            # When the old diary actually ends, do not treat unobserved parts as negative.
            if charge:rows.append((r["id"],portrait(r,age),before,after,charge))
        self.table[k]=rows;return rows
    def ask(self,p,age,look,branch_count):
        before=evidence_delta(p,age);q=portrait(p,age)
        eligible=[j for j in range(2) if before[j] is None]
        rows=sorted(self.training_rows(age,look),key=lambda w:(distance(q,w[1]),str(w[0])))[:16]
        pstar=[];pfull=[]
        for j in range(2):
            y=[s[3][j] for s in rows if s[2][j] is None]
            # These are shrinkage baselines for planning, not empirical certificates.
            pstar.append((sum(d is not None and d!=0 for d in y)+.25)/(len(y)+1) if j in eligible else 0.)
            pfull.append((sum(d is not None for d in y)+.5)/(len(y)+1) if j in eligible else 0.)
        ct=(fsum(r[-1] for r in rows)+look*branch_count)/(len(rows)+1)
        focus=max(eligible,key=lambda j:(pstar[j],pfull[j],-j))
        return Forecast(tuple(pstar),tuple(pfull),ct,tuple(r[0] for r in rows),focus)
