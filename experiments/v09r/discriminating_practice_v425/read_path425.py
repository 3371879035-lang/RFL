# The independent wire had no t6. Exercise a nonempty reader on the first archived open case, never read Y.
from exam425 import *
def check():
 r=P23/'practice1'/'data_0.npz';t=P23/'trace_new'/'p_0.npz';m=read(P23/'trace_new'/'done.json')['workers'][0];assert sha(r)==m['oldsha'] and sha(t)==m['sha'];N,M,C,R,W,eq,rd,mi=setup(True);B=eq[0]
 with np.load(r) as d,np.load(t) as tr:
  n=int(np.flatnonzero(d['fund']&(d['inc']==0))[0]);fields=[d[k][n:n+1] for k in ('root','px','stats','inc','first','receipt')];p=parents(M,C,R,W,B,*fields)[0];O=d['O'][n];X=tr['X'][n];E=embed(B,*[fields[j] for j in (0,1,2,4,5,3)])[0];origin=int(d['id'][n])
 J=p['J'];v=initial424(eq,p,int(O[0,J]),X[0,J],0);q=v['q'];T=p['s'] if not q else 1-p['s'];k5=int(O[1,T]);b=disposition(v,k5,X[1,T],B);ca=rd.prepare(E,p['j'],int(O[0,J]),q,k5,b['m']);seq=[T,1-T];k6=[int(O[2,j]) for j in seq];x6=[X[2,j] for j in seq];res=retained(rd,ca,k6,x6,int(O[3,T]),X[3,T],mi['weights'],mi['kappa'],1,v['sum_before']+DU[k5],b['af'],b['ae'])
 # Reassign only the ignored probe result as a wiring perturbation; do not count as real feedback.
 k6[1-ca['ask']]=(k6[1-ca['ask']]+3)%8
 re=retained(rd,ca,k6,x6,int(O[3,T]),X[3,T],mi['weights'],mi['kappa'],1,v['sum_before']+DU[k5],b['af'],b['ae']);assert res['value']['active']==re['value']['active']
 mk=emboss(ca);out=dict(case=origin,actual_draws=[4,5,6,7],asked=ca['ask'],already_archived=True,blind_evidence=False,utility_labels_loaded=False,unissued_probe_cannot_change_this_active_value=True,selected=mk['candidates'][ca['ask']],binding=mk['digest'],source=sha(P25/'read_path425.py'));dump(P25/'wire1'/'historical_read_path.json',out);print(out,flush=True)
if __name__=='__main__':check()
