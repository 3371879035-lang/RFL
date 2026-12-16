"""Exploratory only, after blind readout. Price and local cap unchanged; never select by outcome.
Apply same public rule to ALL eight lineages, including those in which it hurts.
"""
from read372b import *
def main():
    out=[]
    for i in C['sources']:
        root=R/str(i);p=root/f"{C['waves']:02}_blind";f=load(p/'forecast.npz');y=load(p/'terminal.npz')['y'];s=load(p/'audit_only.npz')['notice'];n=len(y)
        practices=[read(root/f'{w:02}_practice'/'done.json')['metrics'] for w in range(C['waves'])]
        adoptions=[read(root/f'{w:02}_adopt.json') for w in range(C['waves'])]
        for k in K:
            key=k+'_active';b=f[k+'_b'];q=np.zeros(n,bool)
            for start in range(0,n,C['slate']):
                sl=slice(start,start+C['slate']);v=b[sl];order=np.lexsort((f['coin'][sl],-v))
                q[start+order[v[order]>0][:len(v)//2]]=True
            d=(f[k+'_a'][np.arange(n),s-3].astype(int)-f[k+'_a0'].astype(int))*y
            out.append(dict(source=i,k=k,eligible=n,practice_reads=sum(z[key]['reads'] for z in practices),practice_switched=sum(z[key]['switched'] for z in practices),practice_improved=sum(z[key]['fixed'] for z in practices),practice_harmed=sum(z[key]['spoiled'] for z in practices),adoptions=sum(z[key]['delta']>0 for z in adoptions),actually_bought=int(f[key+'_ask'].sum()),feasible_bought=int(q.sum()),feasible_improved=int((q&(d>0)).sum()),feasible_harmed=int((q&(d<0)).sum()),feasible_ticks=int(C['outcome_ticks']*d[q].sum()-q.sum())))
    csvout(O/'abstention_candidate_all_sources.csv',out)
    for k in K:
        rr=[o for o in out if o['k']==k]
        print(k,'overall raw/fees',sum(o['feasible_improved']-o['feasible_harmed'] for o in rr),sum(o['feasible_bought'] for o in rr),sum(o['feasible_ticks'] for o in rr))
if __name__=='__main__':main()
