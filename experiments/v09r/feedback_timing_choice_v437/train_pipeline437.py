from pathlib import Path
import subprocess,sys,time
H=Path(__file__).resolve().parent
def main():
 while not (H/'experience'/'done.json').is_file():time.sleep(4)
 subprocess.run([sys.executable,'memory437.py'],check=True)
 t0=time.time()
 with (H/'member0.log').open('x') as a,(H/'member1.log').open('x') as b:
  kids=[subprocess.Popen([sys.executable,'-u','learn437.py',str(i)],stdout=f,stderr=subprocess.STDOUT) for i,f in enumerate((a,b))]
  codes=[p.wait() for p in kids]
 assert codes==[0,0],codes
 from memory437 import F,wr,rd,dig
 wr(F/'trained.json',dict(complete=True,members=[rd(F/f'learner_{i}.json') for i in range(2)],start=t0,end=time.time(),src=dig(H/'learn437.py')))
if __name__=='__main__':main()

