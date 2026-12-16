from bridge405 import *
import zipfile,shutil,hashlib
def main():
 run,out=P5/sys.argv[1],P5/sys.argv[2];out.mkdir();rr=j(run/'exit.json');assert rr['complete'];S=j(run/'start.json')['sources'];v4=S4/'feedback_v404_complete'
 for f in v4.glob('*.py'):shutil.copyfile(f,out/f.name)
 for fn in ['public_model.pkl','donor_questions.pkl']:shutil.copyfile(v4/fn,out/fn)
 for fn in ['value405.py','session405.py','MODEL.md']:shutil.copyfile(P5/fn,out/fn)
 for i in S:
  home=out/str(i);home.mkdir();shutil.copyfile(v4/str(i)/'component.pkl',home/'component.pkl');snap=pk(run/str(i)/'last.pkl')
  for k in 'UT':
   d=home/k;d.mkdir()
   for fn in ('actor.pkl','early.npz','component_core.pkl','experience.pkl'):shutil.copyfile(v4/str(i)/k/fn,d/fn)
   save(d/'value405.pkl',snap[k]['feedback'])
 zipname=out.with_suffix('.zip')
 with zipfile.ZipFile(zipname,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
  for f in sorted(out.rglob('*')):
   if f.is_file():z.write(f,f.relative_to(out).as_posix())
 with zipfile.ZipFile(zipname) as z:assert z.testzip() is None
 put(out.parent/(out.name+'_zip.json'),dict(size=zipname.stat().st_size,sha256=hashlib.sha256(zipname.read_bytes()).hexdigest()))
if __name__=='__main__':main()

