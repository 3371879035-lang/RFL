"""Summarize registered comparisons; the two historical conditions share tasks, not independent N."""
import csv,json,statistics
from collections import Counter
from pathlib import Path
E=Path(__file__).resolve().parent;R=E/'run1'/'report'
def get(key):
    with (R/f'{key}.csv').open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sub(rows,**kw):return [v for v in rows if all(v[k]==value for k,value in kw.items())]
def total(rows,key):return sum(int(v[key]) for v in rows)
def sign(x):return int(x>0)-int(x<0)
def comparison(rows,other):
    a={(r['source'],r['bout']):int(r['vsI']) for r in rows};b={(r['source'],r['bout']):int(r['vsI']) for r in other};assert a.keys()==b.keys()
    ds=[sum(v-b[key] for key,v in a.items() if key[0]==str(i)) for i in range(8)]
    return dict(net=sum(ds),by_source=ds,source_better=sum(x>0 for x in ds),source_same=ds.count(0),source_worse=sum(x<0 for x in ds))
def main():
    policies=get('policies');votes=get('votes');renew=get('renewal');novel=get('novelty');tr=get('training');confirm=get('confirm')
    info={}
    for k in ['U','T']:
        pol=sub(policies,k=k);vote=sub(votes,k=k);ren=sub(renew,k=k);cf=sub(confirm,k=k)
        def rows(n,m='raw',w='whole'):return sub(pol,candidate=n,method=m,cut=w)
        def stat(rr):
            return {**{q:total(rr,q) for q in ['tasks','vsI','vsG','improved','worse','different','timely','intact','both','route_steps']},
                'chosenC':sum(r['chosen']==r['candidate'] for r in rr),'sources':comparison(rr,rows('I'))['by_source']}
        a=dict(qualification=dict(non_G=sum(r['I']!='0' for r in ren),kept_arch=sum(r['I']==r['archive'] for r in ren),changed=sum(r['I']!=r['archive'] for r in ren)),
               controls={nm:stat(rows(nm)) for nm in ('I','G','archive','forecast')})
        for nm in ['fit18','fit36','catalog36','sham36']:
            out={}
            for m,w in [('raw','whole'),('ordinary','whole'),('G_gate','whole')]+[(m,w) for m in ['direct','wide','random','wide_full','direct+ordinary','wide+ordinary','random+ordinary','wide_full+ordinary'] for w in ['n6','n18','n36','s320','s640']]:
                rr=rows(nm,m,w);out[m+':'+w]=stat(rr)
            z=sub(novel,k=k,candidate=nm);t=sub(tr,k=k,candidate=nm);ncf=sub(cf,candidate=nm)
            inf=dict(policy=out,novelty={q:total(z,q) for q in ['changed','outside_catalog','wins','loss','net']},
                training={q:total(t,q) for q in ['questions','unique','nonzero','steps','wrong_binding']},
                ordinary_counts=dict(positive=sum(int(r['vsI'])>0 for r in ncf),tie=sum(int(r['vsI'])==0 for r in ncf),negative=sum(int(r['vsI'])<0 for r in ncf)),practice={})
            for met in ['direct','wide','random','wide_full']:
                for w in ['n6','n18','n36','s320','s640']:
                    v=sub(vote,candidate=nm,method=met,cut=w);ct={q:total(v,q) for q in ['n','cost','relevant','positive','negative','take']}
                    ct.update(zero_contest=sum(int(r['available'])==0 for r in v),exhausted_before36=sum(int(r['available'])<36 for r in v),
                              median_informative=statistics.median(int(r['positive'])+int(r['negative']) for r in v),
                              bouts_reversed=sum(int(r['flips'])>=2 for r in v))
                    inf['practice'][met+':'+w]=ct
            a[nm]=inf
        def cmp(n1,m1,w1,n2,m2,w2):
            return comparison(rows(n1,m1,w1),rows(n2,m2,w2))
        a['primary']={
          'direct_minus_wide':cmp('fit36','direct','n36','fit36','wide','n36'),
          'combined_minus_wide_combined':cmp('fit36','direct+ordinary','n36','fit36','wide+ordinary','n36'),
          'combined_minus_ordinary':cmp('fit36','direct+ordinary','n36','fit36','ordinary','whole'),
          'combined_minus_random_combined':cmp('fit36','direct+ordinary','n36','fit36','random+ordinary','n36'),
          'actual_minus_sham_raw':cmp('fit36','raw','whole','sham36','raw','whole'),
          'actual_minus_sham_combined':cmp('fit36','direct+ordinary','n36','sham36','direct+ordinary','n36'),
          'more_training_raw':cmp('fit36','raw','whole','fit18','raw','whole'),
          'more_training_combined':cmp('fit36','direct+ordinary','n36','fit18','direct+ordinary','n36')}
        nong=[r for r in rows('fit36','direct+ordinary','n36') if r['inc_index']!='0']
        a['nonG_primary']=dict(bouts=len(nong),tasks=total(nong,'tasks'),vsI=total(nong,'vsI'),vsG=total(nong,'vsG'))
        info[k]=a
    (R/'summary.json').write_text(json.dumps(info,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
if __name__=='__main__':main()
