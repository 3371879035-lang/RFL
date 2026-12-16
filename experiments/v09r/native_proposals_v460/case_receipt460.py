"""Extract a field case from archived trajectories; no environment or learner is called."""
import sys,json,gzip
from pathlib import Path
root=Path(__file__).resolve().parent
def extract(field,rep):
    res=json.loads((rep/'results.json').read_text('utf8'));cases=[]
    for src,nm in enumerate(('native','fixed')):
        for mode in ('adaptive','one'):
            k=f'paired/{nm}/{mode}'
            for i,rs in enumerate(res['receipt_effects'][k]):
                for typ,y in rs['example'].items():
                    cases.append((nm,mode,i,typ,y))
    # One example per type, using prelisted arm order and the first initialization with such a case.
    picked={}
    for c in cases:
        nm,mode,i,typ,y=c
        if (nm,typ) not in picked:picked[nm,typ]=c
    out=[]
    for nm,arm,seed,typ,y in picked.values():
        raw=field/f"w_{y['window']:03}"/f"raw_{y['shard']}.jsonl.gz";m=2*seed;src=int(nm=='native');active=False;v=dict(source=nm,arm=arm,initialization=seed,type=typ,**y)
        with gzip.open(raw,'rt',encoding='utf8') as f:
            for line in f:
                tag,o=json.loads(line)
                if tag=='roots_prefix_and_roles':
                    active=o[0][0]==y['root'] and o[1]==y['switch']
                    if active:v['prefix']=o[2]
                if not active:continue
                if tag=='before_any_practice' and o[0]==m and o[1]==src:
                    v['three_plans']=o[2];v['question_relative_edit']=o[2][y['question']-1];v['predicted_chance_of_received_token']=o[10][y['question']-1][y['receipt']]
                if tag=='native' and o[0]=='A' and o[3]==111 and 'three_plans' in v and (o[4]==[] or o[4]==v['question_relative_edit']):
                    role='incumbent' if not o[4] else 'challenger';r=o[5]
                    v[role+'_actual_requested']=r['sub'];v[role+'_actual_executed']=[step[2] for step in r['tr']]
                    v[role+'_actual_outcome_bit']=r['bit']
        out.append(v)
    with (rep/'receipt_examples.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
if __name__=='__main__':extract(*[Path(x) for x in sys.argv[1:]])
