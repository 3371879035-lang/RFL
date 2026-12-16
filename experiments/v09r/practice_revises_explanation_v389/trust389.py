import json,argparse
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
E=Path(__file__).resolve().parent
def js(p):return json.loads(p.read_bytes())
def main():
    a=argparse.ArgumentParser();a.add_argument('--wire',action='store_true');f=a.parse_args();r=E/('wire1' if f.wire else 'run1');cfg=js(r/'start.json')['cfg'];assert js(r/'exit.json')['complete'];by=[];allc=defaultdict(Counter)
    for i in cfg['sources']:
        p=r/str(i);train=js(r/'report'/f'source_{i}.json')['actions'];cc=defaultdict(Counter)
        for k in ('U','T'):
            t=k+'_'
            for j in range(cfg['blind_panels']):
                b=p/f'{j:03}_blind'
                with np.load(b/'issued.npz') as a,np.load(b/'action_feedback.npz') as rr:
                    inc=a[t+'a_current'];ic=rr[t+'current_y']
                    for ar in ('old','point','linked'):
                        raw=a[t+'a_'+ar];v=rr[t+ar+'_y'];checked=a[t+'a_checked_'+ar];mask=raw!=inc;take=mask&(checked==raw);skip=mask&~take
                        assert np.all(checked[skip]==inc[skip]);c=cc[k+':'+ar];c['different']+=int(mask.sum());c['take']+=int(take.sum());c['accepted_adv']+=int((v-ic)[take].sum());c['rejected_adv']+=int((v-ic)[skip].sum());c['current_net']+=int(ic.sum())
                        for tag,ii in [('accept',take),('reject',skip)]:
                            yy=(v-ic)[ii];c[tag+'_better']+=int((yy>0).sum());c[tag+'_worse']+=int((yy<0).sum())
            for ar in ('old','point','linked'):
                c=cc[k+':'+ar];d=c['different'];rate=c['take']/d if d else 0.;rawgain=c['accepted_adv']+c['rejected_adv'];practice=train['practice:'+k].get(ar+'/net',0)-train['practice:'+k].get('current/net',0)
                c['training_paired_adv']=practice;c['global_says_yes']=int(practice>0);c['global_net']=c['current_net']+(rawgain if practice>0 else 0);c['countmatch_expected_net']=c['current_net']+rate*rawgain;c['checked_actual_net']=c['current_net']+c['accepted_adv'];c['above_countmatch']=c['checked_actual_net']-c['countmatch_expected_net'];allc[k+':'+ar].update(c)
        by.append(cc)
    with (r/'report'/'trust.json').open('x',encoding='utf8') as f:json.dump(dict(sources=by,total=allc),f,indent=2)
if __name__=='__main__':main()
