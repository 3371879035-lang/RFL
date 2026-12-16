"""Exploratory localization only; read frozen deployments, never relabel the field for fitting."""
from optional_report456 import join,Path,KEY2,BR,np,p
def where(out):
    z,g=join(out,'field');rows=lambda name:dict(zip(KEY2,z['acts'][:,BR.index(name)].T))
    a=rows('can_self');f=rows('can_force_read');u=rows('can_force_unread');ii=np.arange(len(g))
    y=z['yb'].sum(-1);ok=z['vd'].sum(-1)>0;possible=(ok&(y>0)).any(-1);hit=y[ii,a['deployed'].astype(int)]>0
    result={}
    for name,m in [('positive_available',possible),('available_not_used',possible&~hit),('no_measured_positive_available',~possible)]:
        result[name]=dict(rows=int(m.sum()),distinct_A_roots=len(np.unique(z['roots'][m,0])),asked=int(((a['q']>=0)&m).sum()),
          nominated=int(((a['nom']>0)&m).sum()),sent=int(((a['sent']>0)&m).sum()),adopted=int(((a['deployed']>0)&m).sum()),
          forced_best_same_under_all_possible_receipts=int(f['all_symbols_same'][m].sum()),forced_read_changed_nom=int(((f['nom']!=u['nom'])&m).sum()))
    p.wr(out/'where_opportunities_were.json',result)
if __name__=='__main__':
    import sys
    where(Path(sys.argv[1]))
