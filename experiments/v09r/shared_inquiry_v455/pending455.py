"""On the autonomous path: did a previously paid, still-unsettled idea actually reach later whole practice?"""
from report455 import *
def run(out):
    z=read(out,'field');ib=1;ct=Counter();stories=[]
    for i,order in enumerate(z['order']):
        ac=z['action'][i,ib,0];gs=z['gate'][i,ib,0];dp=z['deps'][i,ib,0];obs=z['obs'][i,ib,0]
        for t in range(3,6):
            u=int(order[t]);q=int(ac[u,0])-K-1
            if not (q>=0 and ac[u,1]==0):continue
            ct['pending_return_visits']+=1
            c=int(ac[t,1]) if ac[t,1]>0 else int(ac[t,0])
            if not 1<=c<=K:continue
            c-=1;ct['whole_trial']+=1
            if c==q:ct['same_idea_trial']+=1
            dy=z['Y'][i,ib,0,t].mean()
            if gs[t]>0:
                ct['adopted']+=1;ct['better' if dy>0 else 'tied' if dy==0 else 'worse']+=1
                if c==q:ct['same_idea_adopted']+=1;ct['same_idea_better' if dy>0 else 'same_idea_tied' if dy==0 else 'same_idea_worse']+=1
            if gs[t]>0:
                stories.append(dict(roots=z['roots'][i].tolist(),order=order.tolist(),dossier=u,first_action=ac[u].tolist(),return_action=ac[t].tolist(),hypothesis=int(z['ids'][i,u,q]),verified=int(z['ids'][i,u,c]),first_receipt=int(obs[u]),return_confirmation_sum=int(gs[t]),
                    later_effect=float(dy),future_sign=signs(z['Y'][i,ib,0,t]),return_only_hide_previous_prechoice=int(z['diag'][i,ib,0,t,0,1]),actual_prechoice=int(z['diag'][i,ib,0,t,0,0])))
    (out/'pending_cases.json').write_text(p.enc(dict(counts=dict(ct),adoptions=stories)),encoding='utf8');print(p.enc(dict(counts=dict(ct),first_example=stories[:1])))
if __name__=='__main__':run(Path(sys.argv[1]))
