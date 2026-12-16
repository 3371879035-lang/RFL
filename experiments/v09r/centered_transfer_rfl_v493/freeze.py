from world493 import *
if __name__=='__main__':
 put('roots.json',{k:list(roots(k)) for k in splits})
 files=sorted(p.name for p in D.iterdir() if p.is_file() and p.suffix in {'.py','.md','.json','.pkl','.dll','.cpp','.npz'})
 put('lock.json',dict(time=time.time(),files={k:sha(k) for k in files}))
