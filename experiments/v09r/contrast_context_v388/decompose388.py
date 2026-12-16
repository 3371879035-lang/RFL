from pathlib import Path
import json,argparse
from collections import Counter,defaultdict
E=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',default='irun1');r=E/ap.parse_args().run;cfg=read(r/'start.json')['cfg'];assert read(r/'exit.json')['complete'];dst=r/'interaction';dst.mkdir();total=defaultdict(Counter);examples={};per={}
    for i in cfg['sources']:
        cnt=defaultdict(Counter)
        for ph in ('practice','blind'):
            for j in range(cfg['rounds']):
                p=r/str(i)/f'{j:03}_{ph}';issued=read(p/'issued.json')['experiments'];result=read(p/'actual.json')['receipts']
                for call,z in zip(issued,result,strict=True):
                    for arm,q in z.items():
                        old,new=q['raw'];b,t=old;bb,tt=new;same_b=(b==bb);same_t=(t==tt);kind='same_baseline' if same_b else 'only_baseline' if same_t else 'both_changed';delta=q['effect_changed'];ca=call['k']+'_'+ph+'_'+arm
                        if delta:assert not(same_b and same_t)
                        c=cnt[ca];c.update(n=1,changed=delta,inform=q['inform'],reached=q['reach'],different_t0=q['early_changed'],same_b=int(same_b),same_t=int(same_t))
                        if delta:
                            c[kind]+=1;c['only_if_late_target_already_met_after_early']+=int(not (b&call['goal']) and bool(bb&call['goal']));c['identical_early_exec_but_changed']+=1-q['early_changed'];c['same_X_but_changed']+=q['same_x']
                            if q['inform']:c['flip_'+kind]+=1
                            else:c['uncross_'+kind]+=1
                            label=ca+'_'+kind+('_cross' if q['flip'] else '_not_cross')
                            if label not in examples:examples[label]=dict(source=i,root=call['root'],goal=call['goal'],field=call['rule']['f'],cut=call['rule']['cut'],earlier_requests=[call['nom0'],call[arm]],late_request=call['a'],raw=q['raw'],repair_value=q['y'],changed_actual=q['early_changed'],same_X=q['same_x'],cross=q['flip'],fav=q['fav'])
        per[i]=cnt
        for k,v in cnt.items():total[k].update(v)
    for row in total.values():
        assert sum(row[k] for k in ('same_baseline','only_baseline','both_changed'))==row['changed'] and sum(row['flip_'+k] for k in ('same_baseline','only_baseline','both_changed'))==row['inform']
    with (dst/'readout.json').open('x',encoding='utf8') as f:json.dump(dict(total=total,sources=per,examples=examples),f,ensure_ascii=False,indent=2)
    print('native interaction cases',sum(v['changed'] for v in total.values()))
if __name__=='__main__':main()
