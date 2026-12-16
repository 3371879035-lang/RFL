"""Does the in-scope net advantage repeat on both disjoint frozen panels? A descriptive check, not a new admission rule."""
from measure386 import E,js,save,pack,K,iq,delta,np,Counter,defaultdict
def main():
    r=E/'run1';q=defaultdict(Counter);details=[]
    for i in range(8):
        d=r/str(i);lib=js(d/'frozen386.json')
        for k in K:
            t=k+'_';data=[]
            for j in range(2):
                p=d/f'{j:03}_blind';z=pack(p/'terminal.npz');pr=pack(p/'predictions_before_outcomes.npz');at=pr[t+'elig'];b=pack(p/'before.npz');data.append((iq.features(pr[t+'features']),pr[t+'allow'],delta(z[t+'base_z'][at,None],z[t+'measured_z'],b['goal'][at,None])))
            for ar in ('relative','crossover'):
                name=t+ar;s=q[name];unique={}
                for ei,qs in enumerate(lib[name]):
                    for a,card in enumerate(qs):
                        if not iq.eligible(card):continue
                        scores=[];sizes=[]
                        for Z,allow,Y in data:
                            take=allow[:,a]&iq.inside(Z,card);scores.append(int(Y[take,a].sum()));sizes.append(int(take.sum()))
                        sig=str((a,card['when']));unique[sig]=(scores,sizes);s.update(tested=1,positive_across=int(sum(scores)>0),had_cases_both=int(all(sizes)),first_positive=int(scores[0]>0),second_positive=int(scores[1]>0),both_positive=int(min(scores)>0),first_positive_second_no_witness=int(scores[0]>0 and sizes[1]==0),at_least10_inside=int(sum(sizes)>=10),positive_with_10=int(sum(scores)>0 and sum(sizes)>=10))
                        details.append(dict(source=i,origin=k,method=ar,window=ei,action=a,inside_sizes=sizes,signed_net=scores))
                s.update(unique_conditions=len(unique),unique_positive_both=sum(min(v[0])>0 for v in unique.values()))
    save(r/'report'/'two_panels.json',dict(count=q,cards=details));print(q)
if __name__=='__main__':main()
