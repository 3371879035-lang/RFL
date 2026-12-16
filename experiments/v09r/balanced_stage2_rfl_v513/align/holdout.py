from matrix513 import *
import panelA,panelT
if __name__=='__main__':
 m=read('roots.json')
 if sys.argv[1]=='plan':
  check('post.finish')
  if Path.cwd().name=='base':
   h=jobs(start,m['cross']);dump('shared.pkl',h)
  else:h=raw('../base/shared.pkl')
  dump('x.menu',jobs(plan,h))
  dump('x.flow',jobs(panelT.flow,m['xf']))
  dump('x.transfer',jobs(panelA.plan,m['xu']))
 else:
  op=read('../X.open')
  assert op['seal']==sha('../X.seal') and sha('x.menu')==read('../X.seal')['files'][Path.cwd().name+'/x.menu']
  dump('x.menu.grade',jobs(grade,raw('x.menu')))
  dump('x.transfer.grade',jobs(panelA.grade,raw('x.transfer')))
