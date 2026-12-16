"""Time and first-party practice counts, learning trajectories, real deployment effects and retention."""
from pathlib import Path
import csv,json
from collections import Counter,defaultdict
E=Path(__file__).resolve().parent;R=E/'run1';O=R/'report'
def read(path):return json.loads(path.read_text(encoding='utf8'))
def get(name):
    with (O/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def group(rs,keys):
    g=defaultdict(list)
    for r in rs:g[tuple(r[k] for k in keys)].append(r)
    return g
def si(rs,k):return sum(int(r[k]) for r in rs)
def sf(rs,k):return sum(float(r[k]) for r in rs)
def metric(rr):
    elig=si(rr,'eligible');nz=si(rr,'informative');return {**{k:si(rr,k) for k in ('tasks','eligible','informative','different','improved','worse','net','timely','intact','both','route_steps')},
        'nll':sf(rr,'full_nll')/elig,'occ_nll':sf(rr,'occ_nll')/elig,'sign_nll':sf(rr,'sign_nll')/nz,'acc_on_consequence':si(rr,'correct_sign')/nz,
        'by_lineage':[sum(int(r['net']) for r in rr if int(r['source'])==i) for i in range(8)]}
def comp(rs):
    elig=si(rs,'eligible');nz=si(rs,'informative');return {**{k:si(rs,k) for k in ('changed','better','worse','net')},'nll_delta':sf(rs,'full_loss_delta')/elig,'sign_delta':sf(rs,'sign_loss_delta')/nz,
      'by_lineage':[sum(int(r['net']) for r in rs if int(r['source'])==i) for i in range(8)]}
def save(name,data):(O/(name+'.json')).write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
def main():
    assert read(O/'account.json')['complete'];waves=read(R/'exit.json')['waves'];info=read(R/'training_end.json');d={}
    pol=group(get('policies'),('k','phase','name'));cs=group(get('comparisons'),('k','phase','comparison'));qq=group(get('inquiries'),('k','method'));ad=group(get('adoptions'),('k','method','arm'));tr=group(get('transfer'),('k','phase','method','head'));fits=get('fits')
    quarters=[list(range(j*waves//4,(j+1)*waves//4)) for j in range(4)]
    curve=[];clocks=[json.loads(s) for s in (R/'completed_waves.jsonl').read_text(encoding='utf8').splitlines()]
    for k in ('U','T'):
        summ={};dd={}
        for (key,ph,nm),rr in pol.items():
            if key!=k or ph=='trial':continue
            summ[ph+'/'+nm]=metric(rr)
            if ph=='field':
                for j,inds in enumerate(quarters):summ[f'quarter{j+1}/'+nm]=metric([r for r in rr if int(r['bout']) in inds])
                for (bs,),sub in group(rr,('bout',)).items():
                    b=int(bs);v=metric(sub);curve.append(dict(k=k,wave=b+1,name=nm,paid_per_line_before=64*b,elapsed_train_seconds_before=round(clocks[b-1]['seconds'],2) if b>0 else 0.,tasks=v['tasks'],net=v['net'],timely=v['timely'],intact=v['intact'],both=v['both'],sign_nll=v['sign_nll'],occ_nll=v['occ_nll'],full_nll=v['nll']))
        for (key,ph,nm),rr in cs.items():
            if key==k and ph!='trial':dd[ph+'/'+nm]=comp(rr)
        inquiry={};ret={};fresh={}
        for (key,m),rr in qq.items():
            if key!=k:continue
            n=si(rr,'n');nz=si(rr,'nz');inquiry[m]={**{a:si(rr,a) for a in ['n','cost','dispute','conseq','nz','same_random']},'mean_direction_info':sf(rr,'direction_ig')/n,'mean_joint_info':sf(rr,'ig')/n,'pre_nll':sf(rr,'pre_full_nll')/n,'pre_sign':sf(rr,'pre_sign_nll')/nz}
        for (key,m,nm),rr in ad.items():
            if key==k:ret[m+'/'+nm]=dict(trials=len(rr),adopted=si(rr,'took'),delta_on_trial=si(rr,'gain'),types=Counter(r['choice'] for r in rr))
        for (key,ph,m,nm),rr in tr.items():
            if key==k:fresh[ph+'/'+m+'/'+nm]={a:si(rr,a) for a in ['changed','better','worse','vs_old_port','novel','novel_better','novel_worse','novel_net']}
        d[k]=dict(policy=summ,comparisons=dd,inquiry=inquiry,adoption=ret,transfer=fresh)
    with (O/'curves.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(curve[0]));w.writeheader();w.writerows(sorted(curve,key=lambda r:(r['k'],r['name'],r['wave'])))
    stats=dict(waves=waves,training_seconds=info['seconds'],time_is_training_not_archive=info['why'],paid_per_history_method_source=64*waves,paid_with_old_36=64*waves+36,sources=8,fit_records=len(fits),peak_gradient=max(float(r['gradient']) for r in fits),not_converged=sum(r['converged']!='True' for r in fits),training_cost=info['cost'],blind_cost=read(R/'exit.json')['final_cost'])
    save('summary',dict(run=stats,results=d))
if __name__=='__main__':main()
