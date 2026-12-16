"""Posthoc checkpoint/recorded-observation inspection. Zero environment or optimizer calls."""
import collections
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from core import Network,LegacyNetwork,MemoryBank,MemoryView,packed,tensors,fingerprint

HERE=Path(__file__).resolve().parent
torch.set_num_threads(1)

def image(bits):
    import base64
    return np.unpackbits(np.frombuffer(base64.b64decode(bits),dtype=np.uint8))[:2205].reshape(5,21,21)

def main():
    out=[]
    for domain in ('pursuit','generic'):
        for seed in (307,311,313):
            d=HERE/f'pilot_run1/{domain}_{seed}'
            result=json.loads((d/'result.json').read_text())
            for group in result['parameters']:
                checkpoint=torch.load(d/f'{group}_final.pt',map_location='cpu',weights_only=False)
                torch.manual_seed(seed)
                initial=LegacyNetwork() if group=='Q-reference' else Network(group.startswith('temporal'))
                assert fingerprint(initial)==result['initial'][group]
                final=LegacyNetwork() if group=='Q-reference' else Network(group.startswith('temporal'))
                final.load_state_dict(checkpoint['network']);final.eval()
                assert fingerprint(final)==result['evaluations']['6'][group]['0.0']['model']
                delta={}
                a=initial.state_dict();b=final.state_dict()
                for prefix in ('q','facts','effect','actor','condition','sequence','value'):
                    names=[n for n in a if n.split('.')[0]==prefix]
                    if names:
                        delta[prefix]=float(sum((b[n]-a[n]).double().square().sum() for n in names).sqrt())
                bank=MemoryBank();bank.ids=checkpoint['memory_ids'];bank.nodes=checkpoint['memory_nodes']
                records=[]
                with gzip.open(d/f'round0006_{group}.jsonl.gz','rt',encoding='utf-8') as f:
                    for line in f:
                        r=json.loads(line)
                        if r.get('purpose')=='ordinary':records.append(r)
                indices=np.linspace(0,len(records)-1,32,dtype=int)
                rows=[]
                for i in indices:
                    r=records[i];ob=r['source'];legal=np.zeros(16,bool);legal[ob['legal']]=True
                    recent=tuple((image(x['image_bits']),np.array(x['vector'],np.float32),x['action']) for x in r['recent'])
                    view=MemoryView(bank,r['memory_view']['frontier'],tuple(r['memory_view']['extra']))
                    rows.append(packed((image(ob['image_bits']),np.array(ob['vector'],np.float32),legal),view,recent))
                with torch.no_grad():
                    batch=tensors(rows);prediction=final(batch)
                    q=prediction['q'].masked_fill(~batch[2],-1e9).argmax(-1)
                    extra={}
                    if group!='Q-reference':
                        logits=prediction['policies'][:,2 if group.endswith('conditional') else 1].masked_fill(~batch[2],-1e9)
                        actor=logits.argmax(-1);prob=logits.softmax(-1)
                        extra=dict(actor_hist=dict(collections.Counter(map(int,actor))),q_hist=dict(collections.Counter(map(int,q))),
                                   actor_q_disagreement=float((actor!=q).float().mean()),
                                   mean_greedy_probability=float(prob.max(-1).values.mean()))
                before=result['evaluations']['0'][group]['0.0'];after=result['evaluations']['6'][group]['0.0']
                out.append(dict(domain=domain,seed=seed,group=group,parameter_change_l2=delta,
                                greedy_eval_rows_equal=before['rows']==after['rows'],
                                final_eval_actions=after['actions'],sampled_recorded_states=32,**extra))
    result=dict(environment_steps=0,optimizer_calls=0,new_policy_evaluations=0,
                description='32 actual recorded final-round states per trained model; checkpoint inference only, not a counterfactual policy rollout',
                records=out)
    (HERE/'diagnosis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
