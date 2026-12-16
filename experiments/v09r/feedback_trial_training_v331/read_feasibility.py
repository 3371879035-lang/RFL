"""Post-hoc count of trial forecasts already ruled out by the visible remaining goal mask."""
from collections import Counter
from pathlib import Path
import gzip,json
P=Path(__file__).resolve().parent/"run1"
counts={}
for i in range(8):
    refs={}
    with gzip.open(P/f"life{i}.jsonl.gz","rt",encoding="utf8") as f:
        for line in f:
            r=json.loads(line)
            if r["event"]=="journey" and r["purpose"]=="dev_current":
                refs[r["root"]]=r
            if r["event"]!="ask":continue
            z=refs[r["root"]];t=int(r["edit"].split("-")[0][1:])
            mask=z["trace"][t]["at"]["x"][-1];base=z["z"];can_gain=bool(mask&~base)
            c=counts.setdefault(r["arm"]+str(r["slot"]),Counter())
            c["n"]+=1;c["cannot_gain_at_chosen_site"]+=not can_gain
            c["forecast_gain"]+=r["expected"]=="gain"
            c["forecast_gain_when_impossible"]+=r["expected"]=="gain" and not can_gain
            c["forecast_harm_when_impossible"]+=r["expected"]=="harm" and base==0
with (P/"feasibility.json").open("x",encoding="utf8") as h:json.dump(counts,h,indent=2)
print(counts)

