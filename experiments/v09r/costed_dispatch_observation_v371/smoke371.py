"""Independent wiring stream; distinct roots and seed. No scored output informs any training setting."""
from run371 import *
def main():
    folder=E/'wiring1';folder.mkdir()
    C.update(seed=37181021,starts={k:210000000+3000000*j for j,k in enumerate(C['phases'])},phases=dict(field=48,practice=360,trial=72,blind=96),tickets=12)
    B.setup_cpu();life=Life(0,folder);c=life.train(0);d=life.blind(1)
    for k in K:
        assert life.history[k].n.sum()==12
        for ph in ('000_field','000_trial','001_blind'):
            a=rd(life.root/ph/'forecast.npz');z=rd(life.root/ph/'decided.npz')
            assert (a[k+'_live_learned_ask'].sum()==a[k+'_live_random_ask'].sum())
            assert not np.any((a[k+'_live_learned_ask'])&(z['notice']<3))
    save(folder/'exit.json',dict(complete=True,training=c,blind=d))
if __name__=='__main__':main()
