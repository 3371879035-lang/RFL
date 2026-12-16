from fit469 import *
if __name__=='__main__':
 import sys
 k=int(sys.argv[1]);train('short'+str(k),list(roots('warm'))[k*320:k*320+192])

