"""Matched forecast diagnostics. Fixed before seeing any formal evaluation or adoption."""
from pathlib import Path
import sys,argparse
from read381 import E,rd,nz,save,np,K,R,value,flow,Counter,defaultdict,ProcessPoolExecutor
def one(arg):
    root,i=arg;w=root/str(i);wc=rd(root/'exit.json')['waves'];cfg=rd(root/'start.json')['cfg'];cs=defaultdict(Counter);by=[]
    for j in range(wc['explore']):
        d=w/f'{j:03}_explore';b=nz(d/'before.npz');q=nz(d/'early_commit.npz');l=nz(d/'late_commit.npz');z=nz(d/'observed.npz');sel=q['sel'];g=b['goal'][sel]
        for k in K:
            t=k+'_';zp=z[t+'parent_z_steps'][sel,0];failure=(zp&g)==0
            for f in (0,1):
                prefix=t+str(f)+'_';y=value(zp,z[t+'random_'+str(f)][:,0],g);hot=np.eye(3)[y+1]
                for nm,p in [('casebook',l[prefix+'history_p']),('pooled_book',l[prefix+'pooled_p']),*[(ar,l[prefix+ar+'_forward_p']) for ar in R]]:
                    for cname,mask in [('ordinary',np.ones(len(g),bool)),('parent_failed',failure),('parent_succeeded',~failure)]:
                        pe=p[mask];real=y[mask];v=cs[k+'/explore/'+cname+'/'+nm]
                        v.update(n=len(real),brier=float(np.square(pe-hot[mask]).sum()),expected=float((pe[:,2]-pe[:,0]).sum()),actual=int(real.sum()))
                    by.append(dict(source=i,wave=j,origin=k,early_flip=f,model=nm,n=len(g),brier_sum=float(np.square(p-hot).sum())))
    for j in range(cfg['blind_panels']):
        d=w/f'{j:03}_blind';b=nz(d/'before.npz');q=nz(d/'early_commit.npz');z=nz(d/'observed.npz');g=b['goal'];idx=np.arange(len(g))
        for k in K:
            t=k+'_';zp=z[t+'parent_z_steps'][:,0]
            for ar in R:
                ky=t+ar;c=q[ky+'_choice'];p=q[ky+'_p'];pa=q[ky+'_parent_p']
                y=np.column_stack([value(zp,z[ky+'_branch'+str(f)][:,0],g) for f in (0,1)])
                for f in (0,1):
                    for nm,ms in [('all',np.ones(len(g),bool)),('selected',c==f+1),('not_selected',c!=f+1)]:
                        pr=p[ms,f];real=y[ms,f];v=cs[k+'/blind/'+ar+'/'+nm]
                        v.update(n=len(real),brier=float(np.square(pr-np.eye(3)[real+1]).sum()),expected=float((pr[:,2]-pr[:,0]).sum()),actual=int(real.sum()))
                cs[k+'/blind/'+ar+'/parent_prediction'].update(n=len(g),brier=float(np.square(pa-np.eye(4)[zp]).sum()))
                # Separate the price of omitting both programs, of electing the wrong program, and of acting when neither helps.
                yy=np.c_[np.zeros(len(g),int),y][idx,c];best=np.maximum(0,y.max(1))
                v=cs[k+'/blind/'+ar+'/selection'];v.update(n=len(g),help_available=int((best>0).sum()),omitted_with_help=int(((c==0)&(best>0)).sum()),chose_unhelpful_with_help=int(((c!=0)&(best>0)&(yy<=0)).sum()),chose_help=int((yy>0).sum()),chose_harm_when_neither_helps=int(((best==0)&(yy<0)).sum()))
    return i,dict(cs),by
def main():
    import csv
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);r=E/ap.parse_args().root;assert (r/'report'/'summary.json').exists()
    ids=rd(r/'start.json')['cfg']['sources'];dd=defaultdict(Counter);by={};tr=[]
    with ProcessPoolExecutor(max_workers=len(ids)) as p:
        for i,v,stream in p.map(one,[(r,i) for i in ids]):
            for k,cc in v.items():dd[k].update(cc)
            by[str(i)]=v;tr+=stream
    save(r/'report'/'prediction_diagnostic.json',dict(counts=dict(dd),by_source=by))
    with (r/'report'/'prospective_forecasts.csv').open('x',newline='',encoding='utf8') as f:
        cr=csv.DictWriter(f,fieldnames=list(tr[0]));cr.writeheader();cr.writerows(tr)
if __name__=='__main__':main()
