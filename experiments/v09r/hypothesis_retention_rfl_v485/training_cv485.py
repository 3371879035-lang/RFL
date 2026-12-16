# Pre-lock diagnostic-only amendment. No parameter change.
from onpolicy485 import *
if __name__=='__main__':
 old=read('post.json')
 out=fit_post(read('onpolicy.json'))
 assert old['folds']==out['folds']
 (D/'initial_cv.txt').write_bytes((D/'post.json').read_bytes())
 (D/'correct_cv.temp').write_text(N.ar.js(out),encoding='utf8')
 (D/'correct_cv.temp').replace(D/'post.json')
 print(out['cv'])
