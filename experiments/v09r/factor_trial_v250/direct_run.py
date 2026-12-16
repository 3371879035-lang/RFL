import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
import gzip, json, hashlib, time
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
import experiment as e
from direct_program import DirectTrial


OUT=e.HERE/"direct1"


def one(args):
    fam,seed=args
    torch.set_num_threads(1)
    sch,h=e.setup(fam,seed)
    rng=np.random.default_rng(np.random.SeedSequence([seed,2505601]))
    ord1,ord2=rng.permutation(4),rng.permutation(4)
    tie1,tie2=rng.random(2)
    with torch.inference_mode():
        net,mem=e.make_arm("ordinary")
        before=e.parent.old.weight_hash(net)
        focal,trial=None,None
        rec,pre,sn=[],[],{}
        actual_uses=0
        for ep in range(56):
            if ep==16:
                focal=e.focal_fail(pre)
                if focal is not None: trial=DirectTrial(mem,focal,ord1,ord2,tie1,tie2)
            if ep in (16,20,24): sn[str(ep)]=mem.snapshot(focal,sch["diagnostic"])
            if ep==20 and trial is not None:
                trial.nominate(mem)
            menu=e.ALL if ep<24 else sch["menus"][ep-24]
            if ep<16: plan=sch["prefix"][ep]
            elif trial is not None and ep<20: plan=trial.discovery[ep-16]
            elif trial is not None and ep<24: plan=trial.test[ep-20]
            else:
                chosen=None if trial is None else trial.practiced_choice(menu)
                if chosen is None: plan=e.pro.choose_max(mem.trial_scores("ordinary"),menu,sch["tie"][ep][4])
                else: plan=chosen; actual_uses+=1
            env=e.Episode(h["probabilities"],h["uniforms"][ep])
            x=env.obs(); trail=[]
            for j in range(4):
                a=(plan>>j)&1
                nx,fb,term=env.step(a)
                trail.append([x,a,fb,nx,term]); x=nx
            assert term and plan in menu
            y=int(fb[0]); mem.observe(plan,y)
            if ep<16: pre.append((plan,y))
            if trial is not None and 20<=ep<24: trial.confirm_observation(plan,y)
            rec.append(dict(plan=plan,y=y,events=trail))
        after=e.parent.old.weight_hash(net)
        assert before==after and mem.num_real==56
        data=dict(family=fam,seed=seed,arm="direct",focal=focal,snapshot=sn,records=rec,
                  weights_before=before,weights_after=after,parameter_count=sum(p.numel() for p in net.parameters()),
                  direct=None if trial is None else trial.report(),special_menus=actual_uses)
        with gzip.open(OUT/f"{fam}_{seed}.json.gz","xt",encoding="utf8",compresslevel=2) as f:
            json.dump(data,f,separators=(",",":"),allow_nan=False)
    return len(rec),sum(len(r["events"]) for r in rec)


def main():
    OUT.mkdir()
    t=time.monotonic()
    inputs=[e.HERE/n for n in ("direct_protocol.md","direct_program.py","direct_run.py","contract.json","program.py","world.py","experiment.py")] + [e.OUT/"model.pt"]
    pins={str(p):e.sha(p) for p in inputs}
    e.dump(OUT/"start.json",dict(start=datetime.now(timezone.utc).isoformat(),inputs=pins))
    args=[(name,250001+1000*j+k) for k in range(e.C["n"]) for j,name in enumerate(e.C["worlds"])]
    # Fast serial CPU. Does not re-execute any of the eight main policies.
    v=np.sum([one(arg) for arg in args],axis=0).tolist()
    assert v==[17920,71680] and all(e.sha(p)==key for p,key in pins.items())
    out=dict(worlds=len(args),runs=len(args),episodes=v[0],steps=v[1],optimizer_steps=0,elapsed_s=time.monotonic()-t,
             finished=datetime.now(timezone.utc).isoformat())
    e.dump(OUT/"native.json",out); print(json.dumps(out),flush=True)


if __name__=="__main__": main()
