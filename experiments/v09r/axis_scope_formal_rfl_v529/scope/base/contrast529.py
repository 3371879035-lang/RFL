from onpolicy529 import collect
from mix529 import measure
from plant529 import jobs,dump,seal
if __name__=='__main__':
 data=collect('cv')
 dump('cv.grade',jobs(measure,data))
 seal('cv.finish',['cv.open','cv.grade'])
