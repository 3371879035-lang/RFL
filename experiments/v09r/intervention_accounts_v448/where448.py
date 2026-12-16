"""Post-run descriptive localization; the learner never sees either 24-application half."""
from analyze448 import *
def main():
 d=load_data('field',('rt','br','Y','F','nom','fin','modes','q','s','c'));x=d['Y'];y=x.mean(1);a=np.arange(len(x));F=d['F'];halves=[x[:,i::2].mean(1) for i in (0,1)];win=(halves[0]>halves[0][a,F,None])&(halves[1]>halves[1][a,F,None]);bad=(halves[0]<halves[0][a,F,None])&(halves[1]<halves[1][a,F,None]);possible=win.any(1);sel=['self','ordinary','terminal','masked','rich_self','sparse_self','proposed_account','parent_account'];signs={k:[] for k in sel}
 for sh in rd(ROOT/'field'/'done.json')['shards']:
  with gzip.open(ROOT/'field'/('raw_%d.jsonl.gz'%sh['i']),'rb') as f:
   for line in f:
    if not line.startswith(b'["seal448",'):continue
    _,(_,k,nom,fin,fee,price,ds)=json.loads(line)
    if k in signs:signs[k].append(int(np.sign(sum(ds))))
 tab={}
 for k in sel:
  j=ARMS.index(k);nom=d['nom'][:,j];fin=d['fin'][:,j];sg=np.asarray(signs[k]);assert np.array_equal(fin,np.where(sg>0,nom,F));wn=win[a,nom];bn=bad[a,nom];other=nom!=F
  tab[k]=dict(stable_better_nominated=int(wn.sum()),stable_better_retained=int(win[a,fin].sum()),missed_at_nomination=int((possible&~wn).sum()),better_proposed_but_verification_tied=int((wn&(sg==0)).sum()),better_proposed_but_verification_lost=int((wn&(sg<0)).sum()),stable_harm_proposed=int(bn.sum()),stable_harm_accepted=int(bad[a,fin].sum()),all_alternative_proposals=int(other.sum()),all_validation_ties_on_proposals=int((other&(sg==0)).sum()),all_validation_losses_on_proposals=int((other&(sg<0)).sum()))
 S=Cluster(d['rt']);v=[]
 for i in (0,1):
  ya,yb=halves[i],halves[1-i];best=np.where(ya.max(1)==ya[a,F],F,ya.argmax(1));v.append(yb[a,best]-yb[a,F])
 supp=rd(ROOT/'basis'/'lock.json')['dictionary']['fit_modes'];m=d['modes'];small=np.minimum(np.asarray(supp)[m[:,0]],np.asarray(supp)[m[:,1]])
 out=dict(views=len(x),roots=len(S.u),observed_at_least_one_better_both_halves=int(possible.sum()),observed_no_improvement_on_either_half_for_any_action=int(np.sum(np.all((halves[0]<=halves[0][a,F,None])&(halves[1]<=halves[1][a,F,None]),axis=1))),unavailable_crossfit_chooser_x1000=S.ci(1000*(v[0]+v[1])/2),nominations=tab,min_rival_discovery_support_quantiles=np.quantile(small,[0,.1,.5,.9,1]),selected_channels=np.bincount(d['c'][:,0]%8,minlength=8),scope='Offline, 24/24 cross checking, not a cause label or an oracle available to the planner.');wr(ROOT/'bottleneck.json',out);print(enc(out))
if __name__=='__main__':main()

