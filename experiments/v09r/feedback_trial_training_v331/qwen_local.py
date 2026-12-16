import hashlib
import json
import time
from urllib.request import Request,urlopen

MODEL="rfl331-qwen25-05b:q4km"
FILE_SHA="74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
API="http://127.0.0.1:11434/api/"
def post(path,body):
    req=Request(API+path,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=120) as s: return json.load(s)
def identity():
    shown=post("show",{"model":MODEL})
    assert "sha256-"+FILE_SHA in shown["modelfile"] or FILE_SHA in shown["modelfile"]
    with urlopen(API+"tags",timeout=10) as f: tags=json.load(f)["models"]
    entry=next(x for x in tags if x["name"]==MODEL)
    return {"name":MODEL,"gguf_sha256":FILE_SHA,"manifest":entry["digest"],"details":shown["details"],
            "model_card":"https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct",
            "file_source":"https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "template_sha256":hashlib.sha256(shown["template"].encode()).hexdigest()}
def ask(rows,ids,z,memory,seed):
    menu=list(ids)
    fmt={"type":"object","properties":{
        "edit":{"type":"string","enum":menu},
        "expect":{"type":"string","enum":["gain","same","harm"]},
        "why":{"type":"string","maxLength":116}},
        "required":["edit","expect","why"],"additionalProperties":False}
    system=("You design a single falsifiable experiment using observed experience. You do not know the hidden dynamics. "
            "Pick an untried legal time/action change from the menu; the rest of the old policy will execute. "
            "Before testing, predict gain (add goal without losing any), same, or harm (lose any). "
            "Any different class refutes this specific prediction. Give one short reason about observable evidence, not a proven cause. JSON only.")
    situation={"goals":"1=deadline, 2=integrity, 3=both, 0=neither",
               "action_ids":"0 cool, 1 eco, 2 normal, 3 boost",
               "observation_fields":["tick","heat","intake","deadline_slack","current_remaining",
                                     "ready_count","ready_remaining","next_release_in","goal_bits_still_possible"],
               "previous_response_fields":["made","change_in_heat","damage_seen","deadline_missed"],
               "completed_reference":z,"reached_sites":[[f.now.tick,list(f.now.current),f.now.action,list(f.now.past[-4:])] for f in rows],
               "your_recent_experiments_old_and_new_goal_bits":memory,
               "legal_untried_edits":menu}
    messages=[{"role":"system","content":system},{"role":"user","content":json.dumps(situation,separators=(",",":"))}]
    payload=dict(model=MODEL,messages=messages,format=fmt,stream=False,keep_alive="15m",
                 options=dict(seed=seed,temperature=0,num_predict=150,num_ctx=4096,num_thread=6))
    tic=time.perf_counter()
    resp=post("chat",payload)
    elapsed=time.perf_counter()-tic
    raw=resp["message"]["content"]
    try:
        x=json.loads(raw)
        valid=(resp.get("done_reason")!="length" and isinstance(x,dict) and x.get("edit") in ids and
               x.get("expect") in ("gain","same","harm") and isinstance(x.get("why"),str))
    except (TypeError,ValueError): x,valid=None,False
    return dict(request=payload,response=resp,elapsed=elapsed,valid=valid,parsed=x if valid else None)

