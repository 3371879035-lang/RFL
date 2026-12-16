"""Independent CPU runs. No shared mutable models; match initial weights and mini-batches."""
from plant524 import *
import subprocess
if __name__=='__main__':
 k=sys.argv[1]
 pool=[subprocess.Popen([sys.executable,'-B','-u','train524.py',k],env=dict(os.environ,RUN_ARM=a)) for a in 'srd']
 assert [p.wait() for p in pool]==[0,0,0]
 stats=[]
 for a in 'srd':
  z=read(a+'_train'+k+'.json')
  b=load_file=('base_' if k=='2' else '')+a+k+'.npz'
  with np.load(b) as w:
   if a=='s':ref=dict(w)
   z['identical']=sum(int((ref[j]==w[j]).sum()) for j in w.files if j!='temp')
  stats.append(z)
 put('training'+k+'.json',stats)
