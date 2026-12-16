from onpolicy525 import collect
from mix525 import measure
from plant525 import jobs,dump,seal
if __name__=='__main__':
 data=collect('cv')
 dump('cv.grade',jobs(measure,data))
 seal('cv.finish',['cv.open','cv.grade'])
