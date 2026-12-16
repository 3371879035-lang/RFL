from pathlib import Path
import gzip,json,numpy as np,sys
from native460 import p
def run(field,rep,win,sh,rt,sw,m):
    fold=field/f'w_{win:03}';z=np.load(fold/f'data_{sh}.npz');i=int(np.flatnonzero((z['roots'][:,0]==rt)&(z['switch']==sw))[0])
    a=z['actions'][i,m,1];j,s=a[0,0],a[1,0];sy=int(j[1]);q=int(j[0]);xx=z['prepost'][i,m,1,0]
    out=dict(root=rt,sw=sw,initialization_seed=[46011,46023,46041][m//2],trial_slot=q,fee=int(j[2]),symbol=sy,before=xx[0],after=xx[1],read_nom=int(j[4]),seal_nom=int(s[4]),read_dep=int(j[6]),seal_dep=int(s[6]),check_sums=[int(j[8]),int(s[8])])
    want=[(),];active=False;refs={};actual={}
    with gzip.open(fold/f'raw_{sh}.jsonl.gz','rt',encoding='utf8') as raw:
        for ln in raw:
            k,v=json.loads(ln)
            if k=='roots_prefix_and_roles':
                active=(v[0][0]==rt and v[1]==sw)
                if active:g=v[3]
            if not active:continue
            if k=='before_any_practice' and v[:2]==[m,1]:
                pp=[()]+[tuple(map(tuple,pg)) for pg in v[2]];out['offers']=pp;out['predicted_chance_of_real_token']=v[10][q-1][sy]
            if k=='real_reference' and v[0]=='A' and 150<=v[3]<154:refs[v[3]]=v[4]
            if k=='native' and v[0]=='A' and v[3] in (111,150,151,152,153):actual[(v[3],tuple(map(tuple,v[4])))]=v[5]
    fees=[];checking=[];fy=z['future'][i,m,1];fa=z['fail'][i,m,1]
    for r in (j,s):
        got=int(r[4]);dep=int(r[6]);vs=[]
        if r[5]:
            for t in range(150,154):vs.append(p.old.effect(actual[t,pp[got]]['bit'],refs[t],g)-p.old.effect(actual[t,()]['bit'],refs[t],g))
        assert sum(vs)==r[8];checking.append(vs);fees.append(int(r[7]))
    out.update(four_check_differences_read_seal=checking,verification_steps_read_seal=fees,effect_sum_read_seal=[int(fy[r[6]].sum()) for r in (j,s)],
       goal_failures_read_seal=[int(fa[r[6]].sum()) for r in (j,s)],outside_legacy_catalog=bool(j[6]>0 and z['pginfo'][i,m,1,j[6]-1,2]),outside_fixed_shortlist=bool(j[6]>0 and z['pginfo'][i,m,1,j[6]-1,1]),
       practice_requests_left_right=[actual[111,t]['sub'] for t in ((),pp[q])],practice_outcome_bits=[actual[111,t]['bit'] for t in ((),pp[q])])
    return out
if __name__=='__main__':
    f,rep=map(Path,sys.argv[1:]);p.wr(rep/'case_witnesses.json',dict(same_root_kept=run(f,rep,3,6,950015604100577,0,0),same_root_switched=run(f,rep,3,6,950015604100577,1,0),
        adverse_different_root=run(f,rep,3,3,950015304100666,0,2)))
