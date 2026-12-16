"""First eligible chronological examples, not the best blind score. Read stored evidence only."""
from pathlib import Path
import csv,json,gzip
import numpy as np
E=Path(__file__).resolve().parent;R=E/'run1';O=R/'report'
def loadrows(n):
    with (O/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    ads=loadrows('adoptions');tr=loadrows('transfer');fit=loadrows('fits')
    # Compare trial retention to its previous incumbent, then its NEXT ordinary field on fresh tasks.
    seq=sorted((r for r in ads if r['arm']=='portfolio' and r['method']=='direction_info'),key=lambda r:(int(r['source']),int(r['bout']),r['k']))
    fol={(int(r['source']),int(r['bout']),r['k']):r for r in tr if r['phase']=='field' and r['method']=='direction_info' and r['head']=='portfolio'}
    out={};lookup={(int(v['source']),int(v['bout']),v['k']):v for v in seq}
    for row in seq:
        i,b,k=int(row['source']),int(row['bout']),row['k'];n=fol.get((i,b+1,k))
        if not n or int(row['took'])==0:continue
        cat='later_positive' if int(n['vs_old_port'])>0 else 'later_negative' if int(n['vs_old_port'])<0 else 'later_zero'
        if cat not in out:out[cat]=dict(source=i,wave=b+1,k=k,choice=row['choice'],trial_net_vs_actual_old=int(row['gain']),next_field_delta=int(n['vs_old_port']),next_field_changed=int(n['changed']))
        prev=lookup.get((i,b-1,k))
        if prev and int(prev['took'])==0 and 'reject_then_learn' not in out:
            ff=next(d for d in fit if d['source']==str(i) and d['bout']==str(b) and d['k']==k and d['method']=='direction_info' and d['at']=='64' and d['scope']=='newF')
            out['reject_then_learn']=dict(source=i,k=k,previous_wave=b,previous=prev['choice'],new_wave=b+1,paid_records_in_new_fit=int(ff['n']),chose=row['choice'],trial_delta=int(row['gain']),next_field_delta=int(n['vs_old_port']))
    # The first real directional disagreement with nonzero goal consequence after the first mid-wave refit.
    i=0;b=0;key='U/direction_info';shown=None
    with np.load(R/'0_0_ask_frame.npz') as z:orig=z['orig'];goal=z['goal']
    with gzip.open(R/'0_0_training.jsonl.gz','rt',encoding='utf8') as f:
        for ln in f:
            r=json.loads(ln)
            if r['ev']=='predict':shown=r['shown'][key]
            if r['ev']!='answer' or r['t']<32:continue
            receipt=r['receipt'][key];p=np.array(shown['expert']);direction=p[:,2]/(p[:,0]+p[:,2]);j=shown['j']
            if receipt['y']==1 or np.all((direction>.5)==(direction[0]>.5)):continue
            out['first_branch_witness']=dict(source=i,wave=1,k='U',question=r['t']+1,root=shown['root'],goal=int(goal[j]),old_public_send=int(orig[j]),direction_q=direction.tolist(),recommended_request=(orig[j]^(direction>.5)).astype(int).tolist(),no_request=receipt['raw0'],request=receipt['raw1'],y=receipt['y'],steps=receipt['plus']);break
    (O/'examples.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
