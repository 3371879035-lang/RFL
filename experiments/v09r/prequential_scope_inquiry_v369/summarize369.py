"""Report physical inquiries and whole versions separately from predictive fit."""
from pathlib import Path
import csv,json
from collections import Counter
from statistics import median
E=Path(__file__).resolve().parent;O=E/'run1'/'report'
def get(n):
    with (O/(n+'.csv')).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sel(rows,**kw):return [r for r in rows if all(r[k]==str(v) for k,v in kw.items())]
def su(rr,k):return sum(int(r[k]) for r in rr)
def sf(rr,k):return sum(float(r[k]) for r in rr)
def phase(rr):
    n=su(rr,'eligible')
    return dict(bouts=len(rr),tasks=su(rr,'tasks'),eligible=n,nll=sf(rr,'nll')/n,brier=sf(rr,'brier')/n,nll_when_BC_disagree=sf(rr,'nll_dispute')/su(rr,'b_c_dispute'),
                turned_correct=su(rr,'direction_correct'),nonneutral=su(rr,'informative'),better=su(rr,'improved'),worse=su(rr,'worse'),net=su(rr,'vsI'),changed=su(rr,'different'),outside=su(rr,'outside'),outside_net=su(rr,'outside_net'),
                timely=su(rr,'timely'),intact=su(rr,'intact'),both=su(rr,'both'),lineage_net=[su(sel(rr,source=j),'vsI') for j in range(8)],choices=Counter(r['chosen'] for r in rr))
def main():
    pol=get('policies');inq=get('inquiries');cmp=get('comparisons');learning=get('learning');result={}
    for k in ('U','T'):
        rr=sel(pol,k=k,phase='blind');keyset=sorted({(r['name'],r['rule']) for r in rr});p={name+'|'+rule:phase(sel(rr,name=name,rule=rule)) for name,rule in keyset}
        d={}
        for name in sorted({r['name'] for r in cmp}):
            rs=sel(cmp,k=k,name=name)
            d[name]={**{q:su(rs,q) for q in ['changed','better','worse','net']},'nll_delta_per_eligible':sf(rs,'nll_delta')/su(rs,'eligible'),
              'net_by_lineage':[su(sel(rs,source=i),'net') for i in range(8)],
              'nll_delta_by_lineage':[sf(sel(rs,source=i),'nll_delta')/su(sel(rs,source=i),'eligible') for i in range(8)]}
        ac={};cold={}
        for m in ('random','static','adaptive'):
            rs=sel(inq,k=k,method=m);lr=sel(learning,k=k,method=m)
            sc={**{q:su(rs,q) for q in ['plus','same_random','same_static','top_change','dispute','diffBC','meaningful']},
                'n':len(rs),'n640':su(lr,'n640'),'cost640':su(lr,'step_spent'),'avg_ig':sf(rs,'ig')/len(rs),'avg_pre_nll':sf(rs,'proper_before')/len(rs),
                'self_after_logscore_gain':sf(rs,'gain_on_own')/len(rs),'actual_neutral':sum(int(v['signed'])==0 for v in rs)}
            ac[m]=sc
            cold[m]=[dict(b=b,mean_share_prior=sf(sel(lr,bout=b),'share_before')/8,mean_share_post=sf(sel(lr,bout=b),'share_after')/8,mean_final_globalmass=sf(sel(lr,bout=b),'global_mass')/8) for b in range(4)]
        result[k]=dict(blind=p,comparisons=d,inquiry=ac,memory=cold)
    (O/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
if __name__=='__main__':main()
