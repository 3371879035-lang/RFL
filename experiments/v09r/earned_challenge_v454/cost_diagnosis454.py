"""Post-run accounting. No replacement primary outcome, invented price per step, or parameter update."""
from report454 import *
def run(o):
    z=read(o,'field');P=z['policy'];Y=z['Y'].mean(-1);raw=z['rawY'].mean(-1);F=z['F'];r=z['root']
    oldneg=(P[:,0,1]>=16)&(z['prior'][:,0]<0);ad=P[:,0,2]!=F
    d={'old_negative_new_location':{'put_to_test':int(oldneg.sum()),'confirmed':int((oldneg&ad).sum()),'direction_after_adoption':sides(Y[oldneg&ad,0]),'raw_tested_direction':sides(raw[oldneg,0]),
                      'both_future_halves_benefit':int((z['Y'][oldneg&ad,0].reshape(-1,2,16).sum(-1)>0).all(1).sum())}}
    for i in (0,1,4,7,8):
        J=Y[:,i]*(1-P[:,i,4]/BUD);same=P[:,i,2]==F;ct=P[:,i,4].astype(float);extra=ct-P[:,i,3]
        assert np.all(J[same]==0)
        d[ARMS[i]]=dict(kept_original=int(same.sum()),confirmed_before_any_followup=int((ad&(P[:,0,0]<0)).sum()) if i==0 else None,
                total_observed_role_steps=int(ct.sum()),steps_after_common_first=int(np.sum(ct-z['spent'])),whole_verification_steps_if_no_adoption=int(extra[same].sum()),
                mean_whole_verification_steps_given_no_adoption=float(extra[same].mean()),positive_future_by_168=int(((P[:,i,4]<=168)&(Y[:,i]>0)).sum()))
    for j in (1,7,8):
        same=(P[:,0,2]==F)&(P[:,j,2]==F);delta=P[:,0,4]-P[:,j,4];dj=Y[:,0]*(1-P[:,0,4]/BUD)-Y[:,j]*(1-P[:,j,4]/BUD)
        d['self_vs_'+ARMS[j]]=dict(both_kept=int(same.sum()),paired_primary_ties_on_those=int((dj[same]==0).sum()),net_additional_steps_in_those=int(delta[same].sum()),more_equal_fewer_steps=sides(delta[same]))
    (o/'cost_diagnosis.json').write_text(p.enc(d),encoding='utf8');print(p.enc(d))
if __name__=='__main__':run(Path(sys.argv[1]))
