"""Compare measured process changes versus terminal transfer, without running any new world."""
from collections import Counter
import json
from run_324 import OUT,HERE,read


def direction(a,b):
    return -1 if a&~b else int(a!=b)


def delta(x,y,t):
    a=x["trace"][t]; b=y["trace"][t]
    return tuple(int(b[k])-int(a[k]) for k in ("made","heat","damaged","missed"))


def main():
    totals=Counter()
    samples={}
    for p in sorted((OUT/"data").glob("*.json.gz")):
        z=read(p)
        bank={}
        state=None
        for row in z["events"]:
            k,role=row["kind"],row.get("role","")
            if k=="cycle":
                if row["token"]!=state:
                    bank={}
                state=row["token"]
                base={}
                trial={}
                once=set()
                wave=row["wave"]
            elif role in ("diagnose_current","source_scout","scout"):
                base[row["case"]]=row
            elif role in ("source_failure","source_calibrate","acquire_transfer","acquire_local","acquire_coverage"):
                trial[row["case"]]=row
            elif k in ("source_answer","answer"):
                f=row["fact"]; s=f["site"]; root=s["root"]; t=s["tick"]
                m=root,t,f["trial"]
                if m in once:
                    continue
                once.add(m)
                a,b=base[root],trial[root]
                assert a["trace"][:t]==b["trace"][:t]
                assert (a["result"],b["result"])==(f["base"],f["result"])
                key=s["action"],f["trial"],s["current"][-1],f["base"]
                actual=dict(root=root,step=t,action=s["action"],trial=f["trial"],nominal=f["base"],
                            result=f["result"],immediate_delta=delta(a,b,t),seen=s["current"])
                old=bank.get(key)
                bank[key]=actual
                if old is None:
                    continue
                assert old["root"]!=root
                first="same_step_delta" if old["immediate_delta"]==actual["immediate_delta"] else "different_step_delta"
                r,s=(direction(u["nominal"],u["result"]) for u in (old,actual))
                item=first+("_opposite" if r*s<0 else "_same" if r==s else "_changed")
                totals[item]+=1
                if r*s<0:
                    samples.setdefault(item,dict(seed=z["seed"],wave=wave,prior=old,next=actual))
    with (HERE/"process_transfer_readout.json").open("x",encoding="utf8") as f:
        json.dump(dict(counts=totals,examples=samples),f,indent=2)
    print(json.dumps(totals,indent=2),flush=True)


if __name__=="__main__":
    main()

