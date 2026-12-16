import copy,gzip,json,sys,time
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from qwen_local import post,identity
def main():
    out=HERE/"run1";out.mkdir()
    meta=json.loads((HERE.parent/"run1/start.json").read_bytes())
    assert meta["qwen"]==identity()
    contract=json.loads((HERE/"contract.json").read_bytes())
    (out/"start.json").write_text(json.dumps(dict(contract=contract,model=meta["qwen"]),indent=2),encoding="utf8")
    total={k:Counter() for k in contract["conditions"]}; seeds=[]
    with (out/"calls.jsonl").open("x",encoding="utf8") as log:
        for i in range(8):
            with gzip.open(HERE.parent/f"run1/life{i}.jsonl.gz","rt",encoding="utf8") as f:
                first=next(o for line in f if (o:=json.loads(line))["event"]=="llm")
            raw=first["request"]
            known=first["parsed"]["edit"]; menu=raw["format"]["properties"]["edit"]["enum"]
            assert known==menu[0] and len(menu)>1
            local={}
            for name in contract["conditions"]:
                p=copy.deepcopy(raw); context=json.loads(p["messages"][-1]["content"])
                if name in ("reverse_legal_list_in_prompt_only","reverse_both"):
                    context["legal_untried_edits"].reverse()
                p["messages"][-1]["content"]=json.dumps(context,separators=(",",":"))
                if name in ("reverse_edit_enum_in_schema_only","reverse_both"):
                    p["format"]["properties"]["edit"]["enum"].reverse()
                before=time.perf_counter();reply=post("chat",p); cost=time.perf_counter()-before
                try: parsed=json.loads(reply["message"]["content"])
                except ValueError: parsed={}
                got=parsed.get("edit"); valid=got in menu and reply.get("done_reason")!="length"
                local[name]=got if valid else None
                c=total[name];c.update({"calls":1,"valid":valid,"seconds":cost,
                   "original_first":valid and got==menu[0],"original_last":valid and got==menu[-1],
                   "text_first":valid and got==context["legal_untried_edits"][0],
                   "schema_first":valid and got==p["format"]["properties"]["edit"]["enum"][0]})
                log.write(json.dumps(dict(life=i,root=first["root"],kind=name,original=known,
                    request=p,response=reply,valid=valid,elapsed=cost),separators=(",",":"))+"\n");log.flush()
            seeds.append(dict(life=i,root=first["root"],original=known,original_last=menu[-1],replies=local))
            print(i,local,flush=True)
    with (out/"results.json").open("x",encoding="utf8") as f:
        json.dump(dict(conditions=total,per_life=seeds,environment_steps=0,gradient_steps=0),f,indent=2)
if __name__=="__main__":main()

