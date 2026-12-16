"""Read sealed final paths: at fixed spending compare rankings and isolate paid response from ordinary action."""
from read373 import *
PRE=E.parent/'costed_dispatch_observation_v371b'
def rank_match(v,coin,q):
    a=np.zeros(len(q),bool)
    for j in range(0,len(q),C['slate']):
        sl=slice(j,j+C['slate']);ix=np.lexsort((coin[sl],-v[sl]));a[j+ix[:int(q[sl].sum())]]=True
    return a
def one(args):
    root,i,w,panels=args;world=Path(root)/str(i);last=load(world/'frozen.npz');back=load(PRE/'run1'/str(i)/'frozen.npz')
    matched=[];effects=[];value=[];details=[]
    for j in range(panels):
        dd=world/f'{w:03}_blind_{j}';f=load(dd/'before.npz');act=load(dd/'actions.npz');raw=load(dd/'raw.npz');y=raw['y'];s=load(dd/'audit_only.npz')['notice']-3;ii=np.arange(len(y))
        for k in K:
            b=f[k+'_b'];m0=f[k+'_m0'];z=f[k+'_z'];vI=b*m0;qI=f[k+'_inherit_ask'];coin=f['coin'];a0=f[k+'_a0'];aa=f[k+'_a'];dy=(aa[ii,s].astype(int)-a0.astype(int))*y
            freeI=f[k+'_value_by_notice']@back[k+'_live_freq']
            qs={a:f[k+'_'+a+'_live_ask'] for a in AR};qs['inherited']=qI
            vs={a:f[k+'_'+a+'_pred'] for a in AR};vs['inherited']=vI
            for a in list(AR)+['inherited']:
                q=qs[a];actual=int(dy[q].sum());rand=sum(q[st:st+C['slate']].sum()*dy[st:st+C['slate']].mean() for st in range(0,len(y),C['slate']))
                mm={key:int(dy[rank_match(v,coin,q)].sum()) for key,v in vs.items()}
                assert mm[a]==actual
                matched.append(dict(source=i,panel=j,k=k,quota_of=a,reads=int(q.sum()),actual=actual,expected_random=float(rand),**mm))
                for condition,where in [('all',np.ones(len(q),bool)),('old_declined_price',(~qI)&(vI<=C['price'])),('old_declined_cap',(~qI)&(vI>C['price'])),('old_bought',qI)]:
                    yes=where&q;no=where&~q
                    value.append(dict(source=i,panel=j,k=k,arm=a,condition=condition,eligible=int(where.sum()),reads=int(yes.sum()),predicted=float(vs[a][yes].sum()),gain=int(dy[yes].sum()),skipped_but_would_improve=int((no&(dy>0)).sum()),skipped_would_harm=int((no&(dy<0)).sum()),helped=int((yes&(dy>0)).sum()),harmed=int((yes&(dy<0)).sum())))
            for tag in ['live','new']:
                p=k+'_reply_'+tag;ww=last[p+'_response'];nu=np.clip(f[k+'_value_by_notice']+z@ww.T,-1,1);avg=nu@back[k+'_live_freq'];free=f[p+'_a0'];response=f[p+'_a'][ii,s];q=f[p+'_ask']
                switched=response!=free;gain=(response.astype(int)-free.astype(int))*y;da=(free.astype(int)-a0.astype(int))*y
                # b>0 originally only if some announcement could change the action. Count NEW contingency, not raw lookup gain.
                possible=(f[p+'_a']!=free[:,None]).any(1)
                for nm,where in [('all',np.ones(len(q),bool)),('initially_no_reaction',b==0),('initially_could_react',b>0)]:
                    mask=where&q
                    effects.append(dict(source=i,panel=j,k=k,bundle=tag,where=nm,eligible=int(where.sum()),possible=int((where&possible).sum()),paid=int(mask.sum()),paid_switch=int((mask&switched).sum()),paid_improved=int((mask&(gain>0)).sum()),paid_harmed=int((mask&(gain<0)).sum()),free_improved=int((where&(da>0)).sum()),free_harmed=int((where&(da<0)).sum()),information_net=int(gain[mask].sum()),information_ticks=int(40*gain[mask].sum()-mask.sum()),free_net=int(da[where].sum()),before_sq=float(((f[k+'_value_by_notice'][ii,s][where]-y[where])**2).sum()),after_sq=float(((nu[ii,s][where]-y[where])**2).sum()),before_marginal_sq=float(((freeI[where]-y[where])**2).sum()),after_marginal_sq=float(((avg[where]-y[where])**2).sum())))
    return matched,effects,value
def main():
    w=read(R/'exit.json')['waves'];matched=[];effects=[];value=[]
    for i in C['sources']:
        a,b,c=one((str(R),i,w,C['blind_panels']));matched+=a;effects+=b;value+=c
    for name,arr in [('matched_quota',matched),('contingent_reply',effects),('unasked',value)]:csvout(O/(name+'.csv'),arr)
    save(O/'value.json',dict(equal_budget=sumkeys(matched,['k','quota_of'],list(matched[0])[4:]),whole=sumkeys(effects,['k','bundle','where'],list(effects[0])[5:]),skips=sumkeys(value,['k','arm','condition'],list(value[0])[5:])))
if __name__=='__main__':main()
