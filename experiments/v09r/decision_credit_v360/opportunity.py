"""Descriptive only: what part of the measured room for improvement could any Z/F gate reach?"""
from pathlib import Path
from collections import Counter,defaultdict
import gzip,json
E=Path(__file__).resolve().parent;R=E/'run1'
def effect(b,a,g):return -1 if b & ~a else int(bool((a & ~b) & g))
def run():
    results=json.loads((E/'results.json').read_text(encoding='utf8'));all_rows=[]
    for i in results['native']['done']:
        grouped=defaultdict(Counter);ph=None
        with gzip.open(R/f'{i}.jsonl.gz','rt',encoding='utf8') as f:
            for line in f:
                r=json.loads(line);ev=r['ev']
                if ev=='open':
                    ph=r['ph']
                    if ph=='blind':goals=dict(zip(r['ids'],r['goal']))
                elif ph=='blind':
                    if ev=='app_seal':
                        idx={rid:j for j,rid in enumerate(r['ids'])};book=r;bg={}
                    elif ev=='path' and r['r'] in idx:
                        rid=r['r'];j=idx[rid]
                        if r['slot'] is None:bg[rid]=r['z'];continue
                        assert r['slot']==[1,book['offer'][j]]
                        y=effect(bg[rid],r['z'],goals[rid]);z=book['send']['Z'][j];fnow=book['send']['F'][j]
                        gain_if_flip=(1-2*int(z))*y
                        for k in ('all',str(book['anchor'])):
                            c=grouped[k]
                            c.update(eligible=1,disagree=int(z!=fnow),profitable_flip=int(gain_if_flip>0),
                                available_to_comparator=int(z!=fnow and gain_if_flip>0),
                                unavailable=int(z==fnow and gain_if_flip>0),
                                missed_send_both=int(z==fnow and not z and gain_if_flip>0),
                                missed_withdraw_both=int(z==fnow and z and gain_if_flip>0))
        all_rows.append(dict(i=i,groups=grouped))
    pool=defaultdict(Counter)
    for v in all_rows:
        for k,c in v['groups'].items():pool[k].update(c)
    for k,v in pool.items():
        c=results['pooled']['credit'][f'blind/{k}/F']
        assert v['disagree']==c['potential'] and v['available_to_comparator']==c['profitable']
        assert v['unavailable']==v['missed_send_both']+v['missed_withdraw_both']
        assert v['profitable_flip']==v['available_to_comparator']+v['unavailable']
    out=dict(note='Retrospective availability of profitable changes in the one already-issued action. Physical pairs, not an executable oracle and not new training evidence.',pooled=pool,sources=all_rows)
    with (E/'opportunity.json').open('x',encoding='utf8') as f:json.dump(out,f,indent=2)
    print(json.dumps(pool))
if __name__=='__main__':run()
