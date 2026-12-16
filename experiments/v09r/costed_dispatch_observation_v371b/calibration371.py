"""Post-hoc attribution of paid-query optimism. Only evidence available before each training/field outcome.
Sum_{bought} b*c -> Sum_{bought and switched} c -> Sum_{bought and switched} actual gain.
"""
from credit371 import *
def one(arg):
    W,i=arg;root=R/str(i);out=defaultdict(Counter)
    def tally(k,name,b,G,base,act,y,q):
        sw=q&(base!=act);cc=np.divide(G,b,out=np.zeros_like(G),where=b>0);d=(act.astype(int)-base.astype(int))*y
        z=out[k+'/'+name];z.update(n=int(q.sum()),switch=int(sw.sum()),expected_switch=float(b[q].sum()),estimated_gain=float(G[q].sum()),at_actual_switches=float(cc[sw].sum()),real_gain=int(d[q].sum()),fixed=int((q&(d>0)).sum()),spoiled=int((q&(d<0)).sum()))
    for w in range(W+1):
        for ph in (['blind'] if w==W else ['practice','field','trial']):
            p=root/f'{w:03}_{ph}'
            with np.load(p/'forecast.npz') as f,np.load(p/'decided.npz') as z,np.load(p/'terminal.npz') as t:
                y=t['y']
                for k in K:
                    if ph=='practice':
                        b,G,a0,a=f[k+'_b'],f[k+'_G'],f[k+'_a0'],z[k+'_after'];dummy=np.zeros(len(b),bool)
                        q=allocate(G,f['coin'],dummy,False)
                        tally(k,'practice_uniform_all',b,G,a0,a,y,np.ones(len(b),bool));tally(k,'practice_would_choose',b,G,a0,a,y,q)
                    else:
                        for lab in ('live','proposal'):
                            tag=k+'_'+lab;b,G,a0,a=f[tag+'_b'],f[tag+'_G'],f[tag+'_a0'],z[tag+'_learned'];q=f[tag+'_learned_ask']
                            tally(k,ph+'_'+lab,b,G,a0,a,y,q)
    return out
def main():
    w=read(R/'training_end.json')['waves'];d={}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for row in ex.map(one,((w,i) for i in C['sources'])):
            for k,r in row.items():d.setdefault(k,Counter()).update(r)
    for v in d.values():
        v['transition_gap']=v['estimated_gain']-v['at_actual_switches']
        v['value_given_switch_gap']=v['at_actual_switches']-v['real_gain']
    save(O/'calibration.json',dict(posthoc=True,description='model expectation, expectation restricted to actual switches, then actual measured gain; differences are accounting identities, not causal proof',totals=d))
if __name__=='__main__':main()
