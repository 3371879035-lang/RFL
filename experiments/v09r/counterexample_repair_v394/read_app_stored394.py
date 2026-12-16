"""Reconstruct the measured panel from actual receipts and frozen commands, not learner scores."""
from world394 import *
from hyp394 import apply,match
from app_net394 import AR
from concurrent.futures import ProcessPoolExecutor
import argparse
def factual_value(b,z,g):return -1 if b&~z else int(bool(z&~b&g))
def arr2s(x):return set(map(int,x))
def stored(arg):
 r,i,c=arg;dd=r/str(i);lib=js(dd/'library.json');sol=js(dd/'summary.json');out=defaultdict(lambda:defaultdict(Counter));parts=defaultdict(Counter);ex={};counts=Counter();seen={k:{} for k in K};armcost=defaultdict(Counter);weights=defaultdict(list)
 for ph,j in [('practice',u) for u in range(c['train_panels'])]+[('trial',0)]+[('blind',u) for u in range(c['blind_panels'])]:
  d=dd/f'{j:03}_{ph}';z=arr(d/'public_before.npz');pre=js(d/'before_tasks.json');ob=js(d/'ordinary.json');tr=js(d/'intervention_draw.json');real=js(d/'paired_feedback.json');cost=js(d/'physical_cost.json');native={};s4={};s5={}
  with gzip.open(d/'native.jsonl.gz','rt',encoding='utf8') as f:
   for line in f:
    q=json.loads(line);name,sid=q[:2]
    if name=='send4':assert sid not in s4;s4[sid]=q[2:];continue
    if name=='send5':assert sid not in s5;s5[sid]=q[2:];continue
    assert name=='finished' and sid not in native;k,h,root,tag,p,b,paths,submitted,exe=q[2:];key=k+'_';assert b in range(4) and root==z[key+'ids'][h] and len(submitted)==min(6,len(paths)) and exe==[p0[2] for p0 in paths[:len(exe)]] and [o[0]+[o[1]] for o in paths[:4]]==z[key+'O'][h].tolist() and 4<=len(paths)<=14
    at=z[key+'ky'][h].tolist()[1:]+[int(z[key+'ab'][h,p])];assert submitted[:4]==[paths[t][1] if v<0 else v for t,v in enumerate(at)]
    a4=-1;a5=-1;m5=-1;o4=None;o5=None
    if len(paths)>4:
     k2,h2,r2,t2,p2,a4,gen=s4.pop(sid);assert (k2,h2,r2,t2,p2)==(k,h,root,tag,p) and a4==submitted[4];o4=paths[4][0]+[paths[4][1]]
     if tag!='reference':assert o4==z[key+'o4'][h].tolist()
    if len(paths)>5:
     u,did,o5,a5=s5.pop(sid);m5=o5[9];assert o5==paths[5][0]+[paths[5][1]] and (u,did,a5)==(a4,exe[4],submitted[5])
    native[sid]=(k,h,tag,p,b,len(paths),a4,a5,m5,o4,o5,exe)
  assert not s4 and not s5;assert len(native)==cost['episodes'] and sum(v[5] for v in native.values())==cost['steps'];counts.update(cost);used=set()
  def check(k,h,tag,r,rules):
   sid=r['id'];assert sid not in used;used.add(sid);k2,h2,t2,p,b,n,u,v,m,o4,o5,did=native[sid];assert (k,h,tag)==(k2,h2,t2) and [r['bit'],r['steps'],r['req4'],r['req5'],r['nom5']]==[b,n,u,v,m];kk=k+'_'
   if tag=='reference':assert p==0;return b
   assert p==z[kk+'p0'][h];assert (u>=0)==bool(z[kk+'reach'][h])
   if u<0:return b
   x=z[kk+'x'][h];a,op=apply(rules,x,int(z[kk+'base'][h]),z[kk+'legal'][h]);assert a==u
   if o5 is not None:
    inp=zx(x,o4,o5,a,did[4]) if op and op['v']>=0 and op['after'] else ();assert later(op,inp,m)==v
   return b
  for k in K:
   t=k+'_';ret=lib[k]['frozen'];L=[q['recipe'] for q in lib[k]['library']];ops=[]
   for rule in L:raw=dict(rule,gate=[],extra=[]);ops.append([raw]+ret)
   p=pre[k];o=ob[k];rr=tr[k];F=np.array([v['f'] for v in o],bool);pair=np.array(p['candidate_cells'],int).reshape(-1,2);site=defaultdict(list);root_ids=p['roots'];assert root_ids==z[t+'ids'].tolist()
   for t0,(h0,j0) in enumerate(pair):site[int(h0)].append(t0)
   for h in range(len(root_ids)):
    expected=[j0 for j0,rule in enumerate(L) if z[t+'reach'][h] and (rule['u']<0 or z[t+'legal'][h,rule['u']])];assert [pair[v,1] for v in site.get(h,[])]==expected
   eligible=sorted(site);assert len(eligible)==rr['N'] and set(p['normal_order'])==set(p['failure_lottery'])==set(p['uniform_order'])==set(eligible);d0=set(p['normal_order'][:rr['ordinary']])|set([h for h in p['failure_lottery'] if F[h]][:rr['extra_fail']]);du=set(p['uniform_order'][:len(d0)]);assert arr2s(rr['D'])==d0 and arr2s(rr['U'])==du
   rpi=1-(1-(rr['ordinary']/len(eligible) if eligible else 0))*(1-F[eligible]*(rr['extra_fail']/rr['NF'] if rr['NF'] else 0));assert np.allclose(rpi,np.array(rr['pi'])[eligible]);assert rr['NF']==sum(bool(F[h]) for h in eligible)
   actual={int(a):v for a,v in real[k].items()};asked={int(p['assigned'][str(h)]) for h in d0|du} if ph=='practice' else set(range(len(pair)));assert set(actual)==asked
   pack=arr(d/(k+'_learned_from.npz')) if ph=='practice' and len(pair) else None
   if pack is not None:
    assert np.array_equal(pack['ids'],np.array(root_ids)[pair[:,0]]) and np.array_equal(pack['fold'],hashcode(pack['ids'],394831)%2) and np.array_equal(pack['f'],F[pair[:,0]]) and np.isfinite(pack['d']).sum()==len(actual);assert np.allclose(pack['q'],[1/len(site[h]) for h,_ in pair])
   held=ph=='blind';sel=sol['chosen']
   for h,old in enumerate(o):
    root=root_ids[h];g=int(z[t+'g'][h]);original=check(k,h,'base',old['base'],ret);ref=check(k,h,'reference',old['b'],[]);base=factual_value(ref,original,g);assert base==old['y'] and F[h]==(not bool(original&g));assert root not in seen[k];seen[k][root]=ph;options={-1:0};public=site.get(h,[]);outcome={};cx=p['command'].get(str(h),{})
    for idx in public:
     jj=int(pair[idx,1])
     if pack is not None:
      assert pack['arm'][idx].tolist()==[idx==p['assigned'][str(h)] and h in d0,idx==p['assigned'][str(h)] and h in du];assert abs(pack['pi'][idx]-rr['pi'][h])<1e-6
     if idx not in actual:continue
     v=actual[idx];assert (v['root'],v['candidate'],v['h'])==(root,jj,h);bt=check(k,h,'recipe/'+str(jj),v['path'],ops[jj]);df=factual_value(ref,bt,g)-base;assert df==v['delta'];options[jj]=df;outcome[jj]=bt
     if pack is not None:
      assert df==pack['d'][idx];src='original_scope' if match(L[jj]['gate'],z[t+'x'][h]) else 'outside_scope'
      for mode,ids in [('directed',d0),('uniform',du)]:
       if h not in ids:continue
       name=k+'/'+mode;armcost[name].update(paid=1,steps=v['path']['steps']);ct=out['paid'][name+('/base_failed' if F[h] else '/base_succeeded')];ct.update(n=1,help=int(df>0),harm=int(df<0),net=df);st=out['scope'][name+'/'+src];st.update(n=1,help=int(df>0),harm=int(df<0),net=df)
       if mode=='directed':weights[name].append(1/(float(pack['pi'][idx])*float(pack['q'][idx])))
    if ph=='practice':continue
    oracle=max(options.values());cmd=cx['cmd'];un=int(pair[public[0],1]) if public else -1;orig=next((int(pair[v,1]) for v in public if match(L[pair[v,1]]['gate'],z[t+'x'][h])),-1);assert cmd['original_gate']==orig and cmd['unconditional']==un and cmd['hold']==-1
    for n in AR:
     rows=cx['pred'][n];assert len(rows)==len(public);i0=int(np.argmax([v[0] for v in rows])) if rows else -1;s=int(pair[public[i0],1]) if i0>=0 and rows[i0][0]>0 else -1;assert cmd[n]==s
    for n,act in cmd.items():
     df=options[act];name=k+'/'+n;bt=outcome.get(act,original);q=out[ph][name];q.update(n=1,eligible=int(bool(public)),selected=int(act>=0),higher=int(df>0),lower=int(df<0),delta=df,available=int(oracle>0),opportunity_taken=int(df>0 and df==oracle),old_failed=int(F[h]),fixed_target=int(F[h] and bool(bt&g)),lost_target=int(not F[h] and not bool(bt&g)));cost2=0 if act<0 else 1;tag='base_failed' if F[h] else 'base_succeeded'
     if held:
      ct=out['blind_'+tag][name];ct.update(n=1,chosen=cost2,delta=df,help=int(df>0),harm=int(df<0),oracle=int(oracle>0));ap=sel[name] and n!='hold';q=out['deployed'][name];q.update(n=1,higher=int(ap and df>0),lower=int(ap and df<0),delta=df if ap else 0);loc=parts[(k+'/'+n+'/'+str(j))];loc.update(delta=df,higher=int(df>0),lower=int(df<0))
      comp=options[cmd['uniform']];q=out['versus_uniform'][name];q.update(n=1,higher=int(df>comp),lower=int(df<comp),delta=df-comp)
      for kind,b1 in [('corrected_undo_harm',n=='augmented' and df>options[cmd['pooled']] and options[cmd['pooled']]<0),('corrected_new_harm',n=='augmented' and df<options[cmd['pooled']] and df<0),('new_help',n=='augmented' and df>0)]:
       if b1 and k+'/'+kind not in ex:ex[k+'/'+kind]=dict(source=i,history=k,root=root,panel=j,goal=g,base_bit=original,reference_bit=ref,whole_plans={str(int(pair[tv,1])):actual[tv] for tv in public},commands=cmd,net=options,public_predictions=cx['pred'])
  assert used==set(native)
 for key,a in sol['chosen'].items():assert a==(out['trial'][key]['delta']>0)
 for ph in ('trial','blind'):
  for key,row in out[ph].items():
   for f,num in row.items():assert sol['stats'][ph][key][f]==num
 for name,cnt in armcost.items():assert sol['stats']['practice'][name]['paid']==cnt['paid'] and sol['stats']['practice'][name]['steps']==cnt['steps']
 assert counts['episodes']==sol['cost']['episodes'] and counts['steps']==sol['cost']['steps'];wt={key:dict(n=len(v),min=min(v),max=max(v),effectivesize=sum(v)**2/sum(w*w for w in v)) for key,v in weights.items()}
 return dict(source=i,classified=dict(out),panels=parts,examples=ex,cost=counts,armcost=armcost,weight=wt)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--wire',action='store_true');a=ap.parse_args();r=E/('app_wire1' if a.wire else 'app1');assert js(r/'exit.json')['complete'];c=js(r/'start.json')['cfg'];d=r/'readout3';d.mkdir();o=defaultdict(lambda:defaultdict(Counter));p=defaultdict(Counter);et={};ct=Counter();cost=defaultdict(Counter)
 with ProcessPoolExecutor(max_workers=min(4,len(c['sources']))) as pool:
  for v in pool.map(stored,[(r,i,c) for i in c['sources']]):
   put(d/(str(v['source'])+'.json'),v)
   for a,xx in v['classified'].items():
    for k,row in xx.items():o[a][k].update(row)
   for k,x in v['panels'].items():p[k].update(x)
   for k,x in v['examples'].items():et.setdefault(k,x)
   for k,x in v['armcost'].items():cost[k].update(x)
   ct.update(v['cost'])
 put(d/'summary.json',dict(classified=o,panels=p,examples=et,cost=ct,armcost=cost))
if __name__=='__main__':main()

