from shared415 import *
def size(x):return dict(rows=len(x),unique_start_keys=len({v[-1] for v in x}),unique_task_path_and_key=len(set(x)))
old=set()
for path in (OLD/'blind1',OLD/'practice_value_b'/'blind1'):
 for f in (path/'capture').glob('*/*_blind/*_cases.json'):old.update(r['rt'] for r in read(f))
b=[];e=[]
for f in (ROOT/'blind1'/'capture').glob('*/*_blind/*_cases.json'):
 for r in read(f):
  item=(f.parent.parent.name,f.stem[0],r['rt']);b.append(item)
  if 'q' in r:e.append(item)
train=[];weights=[];valid=[]
for path in (OLD/'data_old',OLD/'data_new',ROOT/'practice1'):
 part=[]
 for f in path.glob('*.npz'):
  with np.load(f) as d:
   if 'ids' not in d:continue
   sel=~np.isin(d['panel'],[5,11]) if 'panel' in d else np.ones(len(d['ids']),bool);ids=[(f.stem,int(z)) for z in d['ids'][sel]];part.extend(ids);valid.extend(int(z) for z in d['ids'][~sel])
 train.extend(part);weights.append(dict(archive=path.name,**size(part)))
ks={u[-1] for u in b};t={u[-1] for u in train};res=dict(ordinary=size(b),eligible=size(e),train_rows=len(train),unique_train_start_keys=len(t),train_shards=weights,validation_rows=len(valid),unique_validation_keys=len(set(valid)),blind_train_key_overlap=len(ks&t),blind_validation_key_overlap=len(ks&set(valid)),blind_previous_blind_overlap=len(ks&old));assert not (ks&t or ks&set(valid) or ks&old)
dump(ROOT/'units.json',res);print(res)

