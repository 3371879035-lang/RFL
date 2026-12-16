from pathlib import Path
import csv,json
r=Path(__file__).resolve().parent
def js(f):return json.loads((r/f).read_text(encoding='utf8'))
with (r/'BY_SOURCE.csv').open('x',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['研究','源','相关历史','路径','现场数','候选相对自然净效用','整体试用后相对自然净效用','与指定强对照成对净差','对照定义'])
 for i in range(8):
  a=js(f'run1/readout/{i}.json')['metrics']['blind'];b=js(f'fork2/readout_v2/{i}.json')['metrics']['blind'];d=js(f'route1/readout/{i}.json')['metrics'];s=js(f'sleep1/{i}/blind.json')['metrics']
  for k in 'UT':
   for u in ['condition','matched','old_query','ordinary']:
    n=a[k+'/'+u+'/candidate'];w.writerow(['A',i,k,u,n['n'],n['net_natural'],a[k+'/'+u+'/selected']['net_natural'],n['net_natural']-a[k+'/ordinary/candidate']['net_natural'],'普通补练候选'])
   for ro in ['directed','ordinary']:
    x=k+'/'+ro+'/';n=b[x+'full'];w.writerow(['B',i,k,ro,n['n'],n['relative_natural'],b[x+'selected']['relative_natural'],n['relative_natural']-b[x+'fixed_early']['relative_natural'],'早步保持的候选'])
    for nm in ['full','constant','half','relative','fixed_early']:
     n=d[x+nm];w.writerow(['D',i,k,ro+'/'+nm,n['n'],n['rel_natural'],d[x+'selected']['rel_natural'],n['rel_constant'],'同源全局代价候选；实选列为该路径的共同最终选择'])
   for nm in ['reset','column','project','replay']:
    n=s[k+'/'+nm];w.writerow(['C',i,k,nm,n['n'],n['relative_natural'],s[k+'/'+nm+'/adopted']['relative_natural'],n['relative_reset'],'换代均匀重置'])

