from pathlib import Path
import json
from scheduler416 import Registry
from actor416 import TestValue
P=Path(__file__).resolve().parent
m=TestValue(P/'values.npz');mem=Registry.restore(m,(P/'case_memory.json').read_text(encoding='utf8'));e=json.loads((P/'receipt_example.json').read_text(encoding='utf8'));b=e['block'];s=e['slot'];p=mem.grant('learn',b,s)
assert (p['uid'],p['side'],p['depth'])==(e['uid'],e['side'],e['depth'])
before=mem.choice('learn',p['uid']);u=mem.pay('learn',b,s,p['uid'],p['side'],e['paid_result']);assert before==e['before'] and u==e['after']
print('stored native decision replay matched',dict(uid=p['uid'],program=mem.cards[p['uid']]['rules'][p['side']],evidence=e['paid_result'][:3],before=before,after=u,prior_only_control=False))

