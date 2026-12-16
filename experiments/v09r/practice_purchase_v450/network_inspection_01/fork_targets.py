"""Measure policy training targets from the real stored paired forks; no network or simulator."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from itertools import repeat
import gzip, hashlib, io, json, struct, time
OUT=Path(__file__).resolve().parent;RUN=OUT.parent/'run_14h_20261210'
F32=struct.Struct('<f')
NAMES='n positive zero negative same_nom same_final both_F both_F_spend_more both_F_spend_more_steps zero_spend_more zero_spend_more_steps diff_nom_both_F total_delta total_cost_diff predicted'.split()
L=len(NAMES)
def run(wi):
    world=RUN/'waves'/f'{wi:04d}';manifest=json.loads((world/'wave.json').read_bytes());groups=defaultdict(lambda:[0.]*L)
    def add(name,v):
        r=groups[name]
        for i,u in enumerate(v):r[i]+=u
    for sh in manifest['shards']:
        i=sh['i'];raw=(world/f'raw_{wi}_{i}.jsonl.gz').read_bytes()
        assert hashlib.sha256(raw).hexdigest()==sh['raw']
        n=0;active=False
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as f:
            for line in f:
                if line.startswith(b'["public",['):
                    F=int(line.split(b',',3)[2]);menus={};on=None;active=True;continue
                if not active:continue
                if line.startswith(b'["menu",'):
                    nm,qs,live,a,g,nom,lead=json.loads(line)[1]
                    menus[int(nm!='first')]=(qs,live,a,g,nom,lead)
                elif line.startswith(b'["entry",'):_,on=json.loads(line)[1]
                elif line.startswith(b'["end_case",'):active=False
                elif line.startswith(b'["teach",'):
                    dep,aa,ref,forks,base,ut=json.loads(line)[1];qs,live,pick,pre,_,_=menus[dep]
                    assert aa==qs and on is not None and (live==-1 or live==pick)
                    y0=F32.unpack(F32.pack(base))[0];rnom,rfin,rc=ref[:3]
                    for q,t,y in zip(qs,forks,ut):
                        n+=1;nom,fin,c=t[:3];d=y-y0;dx=c-rc;ff=fin==rfin==F
                        vals=(1,d>0,d==0,d<0,nom==rnom,fin==rfin,ff,ff and dx>0,dx if ff and dx>0 else 0,d==0 and dx>0,dx if d==0 and dx>0 else 0,ff and nom!=rnom,d,dx,pre if pick==q else 0.)
                        add(f'family/{dep}',vals)
                        if q==pick and wi>0:
                            key=f'top/{dep}/'+('buys' if live>=0 else 'skips')
                            add(key,vals)
                            if dep==1 and on:
                                add(key+'/after_policy_first',vals)
                                if wi>=372:add(key+'/after_policy_first/last_quarter',vals)
        assert n==sh['counts'].get('label_pairs',0)
    return dict(groups)
def main():
    st=time.monotonic();desc=json.loads((RUN/'training.json').read_bytes());acc={}
    with ProcessPoolExecutor(6) as ex:
        for g in ex.map(run,range(desc['waves']),chunksize=2):
            for k,v in g.items():
                if k not in acc:acc[k]=[0.]*L
                for j,z in enumerate(v):acc[k][j]+=z
    a={k:dict(zip(NAMES,[int(x) if j<12 else x for j,x in enumerate(v)])) for k,v in acc.items()}
    for m,t in [('n','label_pairs'),('positive','target_pos'),('negative','target_neg'),('zero','target_zero')]:
        assert sum(a[f'family/{d}'][m] for d in (0,1))==desc['counts'][t]
    out=dict(waves=desc['waves'],shards=desc['waves']*8,seconds=time.monotonic()-st,groups=a,
             note='Prospective at historical collection time, not the final checkpoint on held-out roots. Raw fork means count trials; the predicted accumulator is meaningful only for top/* groups.')
    with (OUT/'training_forks.json').open('x',encoding='utf8') as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print('counted',a['family/0']['n']+a['family/1']['n'],flush=True)
if __name__=='__main__':main()
