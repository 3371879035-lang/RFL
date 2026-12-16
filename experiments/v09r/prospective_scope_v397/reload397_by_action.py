"""Run the saved controllers on their public blind inputs after reloading; no optimizer and no simulator. Check against the commands that were then executed, not against best actions."""
from policy397 import FeedbackPolicy
from experiment397c import Agent,action,probs,tensor,Facts
from second_read397v2 import ROOT,K,js,put,np,phys,Counter
import torch, argparse
from torch import nn
from concurrent.futures import ProcessPoolExecutor
def torchload(d):return torch.load(d,map_location='cpu',weights_only=False)
def assess(arg):
 i,root,C,which=arg;dr=root/str(i);cnt=Counter();info={}
 if which=='late':
  pol={k:FeedbackPolicy(dr,k) for k in K}
  for n in range(C['blind_panels']):
   d=dr/f'{n:03}_blind';me,*_=phys(d)
   with np.load(d/'public_before.npz') as e:
    for k in K:
     q=np.load(d/(k+'_before.npz'));g=q['g'];b=q['b'];x=e[k+'_x'];l=e[k+'_legal'];old=js(d/(k+'_early_issued.json'));late=js(d/(k+'_after_receipt_before_terminal.json'))['commands']
     for mode in ['respond','precommit','achieved','empirical','unverified_max']:
      issued,pre=pol[k].request(x,b,g,l,mode);assert np.array_equal(old[mode],issued);obs=[tuple(me[k,h,u][z] for z in ('o4','o5','did')) for h,u in enumerate(issued)];asked,post=pol[k].respond(x,b,issued,g,obs);actual=pre if mode=='precommit' else post;previous=late[mode];diff=np.flatnonzero(np.asarray(previous)!=actual)
      for h in diff:
       u0=int(issued[h]);o=me[k,h,u0];nat=o['nat'];pr=int(previous[h]);now=int(actual[h]);assert mode!='precommit' and nat>=0 and {pr,now}=={5,nat}
       stored=js(d/(k+'_after_receipt_before_terminal.json'))['tables'][str(h)+':'+str(u0)]['post'];assert abs(stored[pr]-stored[now])<2e-6
       raw=js(d/'whole_programs.json')[k]['actual'][h]['branches'];assert raw[str(u0)+':'+str(pr)]['id']==raw[str(u0)+':'+str(now)]['id'];cnt['same_literal_different_representation']+=1
      cnt['exact_codes_'+mode]+=len(b)-len(diff);cnt['matched_'+mode]+=len(b);cnt['already_terminal_'+mode]+=sum(z is None for z in asked)
     q.close()
 else:
  ck=torchload(dr/'continue_state.pt')
  for k in K:
   pop=ck['population'][k];near=nn.Sequential(nn.Linear(len(pop['mu']),72),nn.SiLU(),nn.Linear(72,4));info[k]={'ordinary_rows':len(pop['y']),'learners':{}}
   def decide(pair,x,b,g,z,group):
    st,pa=pair;ag=Agent.restore(st,None,C);near.load_state_dict(pa)
    with torch.no_grad():p=probs(near(tensor((x-pop['mu'])/pop['sd'])))
    q=ag.forward(x,b,g,p);return action(q['pooled'] if group else ag.policy(q)[0],z,b)
   for role in ['inquire','yoked','practice']:
    l0=ck['learners'][k+'/'+role];rows=l0['training_rows'];new=l0['model']['mem'];already=set(int(v[-1]) for v in rows[:l0['fit_n']]);later=set(v['root'] for v in new);assert not already&later;info[k]['learners'][role]=dict(physical_comparisons=len(rows),trained_rows=l0['fit_n'],witness_training_rows=len(l0['transport_rows']),not_yet_distilled=len(new),selected=ck['selection'][k,role],retained=ck['retention'][k,role])
   for n in range(C['blind_panels']):
    d=dr/f'{n:03}_blind';q=np.load(d/(k+'_before.npz'));x,b,g=q['x'],q['b'],q['goal'];z=dict(legal=q['legal'],reach=q['reach'])
    for t in ['initial','minute_10','minute_20','last']:
     pt=dr/(t+'.pt')
     if not pt.exists():continue
     s=torchload(pt)
     for role in ['inquire','yoked','practice']:
      pre=decide((s[k+'/'+role],s[k+'/passive']),x,b,g,z,False);assert np.array_equal(q[role+'/'+t],pre);cnt[t]+=len(b)
    for role in ['inquire','yoked','practice']:
     for endpoint,tname in [('selection','selected'),('retention','retained')]:
      key=ck[endpoint][k,role]
      if key in ck['recipes']:pre=decide(ck['recipes'][key],x,b,g,z,'_global_' in key);cnt['learned_recipe_rows']+=len(b)
      elif key=='natural':pre=2*b
      elif key=='fixed_live':pre=2*b+1
      elif key=='original':pre=8+b
      elif key=='old_constant':
       # Upstream old estimator itself lives in the parent study; only its actual issued early choices are used here.
       pre=q['old_constant'];cnt['legacy_passthrough']+=len(b)
      else:raise ValueError(key)
      assert np.array_equal(q[role+'/'+tname],pre);cnt[tname]+=len(b)
    q.close()
 return i,dict(counts=cnt,data=info)
def main():
 p=argparse.ArgumentParser();p.add_argument('which',choices=['early','late']);p.add_argument('--wire',action='store_true');a=p.parse_args();r=ROOT/(('second_wire2' if a.wire else 'second2') if a.which=='late' else ('wire3' if a.wire else 'run1'));assert js(r/'exit.json')['complete'];C=js(r/'start.json')['cfg'];out=r/'reloaded_by_action';out.mkdir();total=Counter();results={}
 with ProcessPoolExecutor(max_workers=min(3,len(C['sources']))) as pool:
  for i,ans in pool.map(assess,[(i,r,C,a.which) for i in C['sources']]):results[i]=ans;total.update(ans['counts'])
 put(out/'results.json',dict(counts=total,by_source=results))
if __name__=='__main__':main()
