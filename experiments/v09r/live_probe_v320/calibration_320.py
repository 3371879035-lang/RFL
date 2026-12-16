"""Attribution on the already executed held pairs; no new world actions."""
from collections import Counter, defaultdict
import gzip
import json

from run_320 import C,OUT,hit
from rfl_recurrence import subset_value


def tally(c,offer,y,live,matched):
    g,h=(subset_value(y,z) for z in (live,matched))
    c["n"]+=1
    c["forecast_info"]+=offer["info"]
    c["actual_info"]+=g-h
    c["forecast_live_vs_current"]+=offer["informed"]
    c["actual_live_vs_current"]+=g
    c["forecast_matched_vs_current"]+=offer["blind"]
    c["actual_matched_vs_current"]+=h


def main():
    a=OUT.parent/"analysis1"
    expected=json.loads((a/"summary.json").read_bytes())["counts"]
    result=defaultdict(Counter)
    for p in sorted((OUT/"data").glob("*.json.gz")):
        with gzip.open(p,"rt",encoding="utf8") as f:
            row=json.load(f)
        learned=Counter()
        held=defaultdict(dict)
        snap={}
        depth=0
        for e in row["events"]:
            k=e["kind"]
            if k=="cycle":
                w=e["wave"]
                world=e["world"]
            elif k=="receipt" and e["arm"]!="coverage":
                f=e["fact"]
                if f["reply"] is not None:
                    learned[f["probe"],tuple(f["reply"])]+=1
            elif k=="adopt":
                snap[w]=(world,depth,dict(learned))
                if e["decision"]["role"]!="current":
                    learned.clear()
                    depth+=1
            elif e.get("role") in ("held_live","held_matched","held_current","held_direct"):
                held[w,e["case"]][e["role"][5:]]=e
        for (w,r),g in held.items():
            world,depth,past=snap[w]
            l,m,y,d=(g[k] for k in ("live","matched","current","direct"))
            before=hit(l,depth,"entry")
            if before is None or before["offer"]["mode"]!="ask":
                continue
            q=before["offer"]
            now=hit(l,depth,"answer")
            if now is None or not now["open"]:
                group="unavailable"
            else:
                n=past.get((q["action"],tuple(now["reply"])),0)
                group="seen" if n else "unseen_exact_reply"
            for name in ("all_held_probes",world,group):
                c=result[name]
                tally(c,q,y["result"],l["result"],m["result"])
                c["actual_live_vs_direct"]+=subset_value(d["result"],l["result"])
                if now is not None and now["open"] and now["action"]!=hit(m,depth,"answer")["action"]:
                    c["actual_second_action_changed"]+=1
                if q["commit"] is None:
                    c["actual_probe_alone_n"]+=1
                    c["forecast_probe_alone"]+=q["pre"]
                    c["actual_probe_alone"]+=subset_value(y["result"],m["result"])
    n=result["all_held_probes"]["n"]
    assert n==expected["held_asked"]
    assert result["all_held_probes"]["actual_second_action_changed"]==expected["held_flip"]
    sums={name:dict(values) for name,values in result.items()}
    with (a/"readout.json").open("x",encoding="utf8") as f:
        json.dump(sums,f,indent=2)
    print(json.dumps(sums,indent=2),flush=True)


if __name__=="__main__":
    main()

