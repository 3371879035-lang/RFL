from data396 import *
tot=defaultdict(Counter);full=defaultdict(Counter)
for i in range(8):
 d=HERE/'fork2'/str(i)
 for p in sorted(d.glob('*_practice')):
  if not (p/'experienced_quartets.json').is_file():continue
  f=js(p/'experienced_quartets.json');q=js(p/'questions_before_fork.json')
  for k in K:
   for ro in ['directed','ordinary']:
    for t,s in zip(q[k][ro],f[k][ro]):
     key=k+'/'+ro+'/'+('failure_triggered' if t['why']=='failure_inquiry' else 'other');v=s['kappa'];tot[key].update(n=1,plus=int(v>0),minus=int(v<0),net=v)
 d=HERE/'route1'/str(i)
 for p in sorted(d.glob('*_blind')):
  Z=arr(p/'public_before.npz');early=js(p/'issued_early.json')['plans'];late=js(p/'late_before_service.json');actual=js(p/'real_programs.json');ordinary=js(p/'service.json')
  for k in K:
   z=pubz(Z,k);pre={ (v['h'],v['u']):v['nat'] for v in late[k]['prefix']};old=early[k]['early']['natural']
   for h,row in enumerate(actual[k]):
    b=ordinary[k][h]['ref']['bit'];u=old[h];g=int(z['g'][h]);rc=row['branches'];v0=rc[f'{u}/{pre[h,u]}']['bit'];suc=bool(v0&g);y0=uof(b,v0,g)
    for v in [a for hh,a in pre if hh==h and a!=u]:
     ob=rc[f'{v}/{pre[h,v]}']['bit'];dy=uof(b,ob,g)-y0
     # Every legal alternative per starting state, not one independent episode per alternative.
     for group in ('all_alternatives','given_natural_goal_'+('met' if suc else 'missed')):
      full[k+'/'+group].update(n=1,plus=int(dy>0),minus=int(dy<0),net=dy)
   for r in ('directed','ordinary'):
    for mode in ('relative','constant','full'):
     y=early[k]['early'][r+'/'+mode]
     for h,ui in enumerate(y):
      u=old[h]
      if ui==u:continue
      g=int(z['g'][h]);b=ordinary[k][h]['ref']['bit'];rc=actual[k][h]['branches'];x0=rc[f'{u}/{pre[h,u]}']['bit'];v=rc[f'{ui}/{pre[h,ui]}']['bit'];dy=uof(b,v,g)-uof(b,x0,g);full[k+'/'+r+'/'+mode+'/'+('met' if x0&g else 'missed')].update(n=1,net=dy,plus=int(dy>0),minus=int(dy<0))
put(HERE/'route1'/'acquisition_shift.json',dict(practice=tot,fresh=full,limits='Descriptive covariate and question selection contrast, not random assignment among failures versus successes; achieved goal used only for retrospective analysis, never to decide the early action.'))
