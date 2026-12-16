"""Post-hoc, frozen: split no queries into no feasible contingent reaction vs deciding not to buy.
The remaining notice was opened only by a post-terminal auditor, not by these deployed arms.
"""
from read372b import *
def main():
    out=[]
    for i in C['sources']:
        p=R/str(i)/f"{C['waves']:02}_blind";f=load(p/'forecast.npz');s=load(p/'audit_only.npz')['notice'];y=load(p/'terminal.npz')['y'];n=len(s)
        for k in K:
            q=f[k+'_active_ask'];axis=np.arange(n);a0=f[k+'_a0'];poss=(f[k+'_a']!=a0[:,None]).any(1);flip=f[k+'_a'][axis,s-3]!=a0;dy=(f[k+'_a'][axis,s-3].astype(int)-a0.astype(int))*y
            out.append(dict(source=i,k=k,eligible=n,possible_reaction=int(poss.sum()),actual_notice_would_change=int(flip.sum()),net_if_always_read=int(dy.sum()),opportunities_improve=int((dy>0).sum()),opportunities_harm=int((dy<0).sum()),bought=int(q.sum()),bought_improved=int((q&(dy>0)).sum()),bought_harmed=int((q&(dy<0)).sum())))
    csvout(O/'reaction_scope.csv',out)
    for k in K:
        sel=[r for r in out if r['k']==k];print(k,[(r['source'],r['possible_reaction'],r['opportunities_improve'],r['opportunities_harm'],r['bought']) for r in sel])
if __name__=='__main__':main()
