from onpolicy516 import collect
from mix516 import measure
from plant516 import jobs,dump,seal
if __name__=='__main__':
 data=collect('cv')
 dump('cv.grade',jobs(measure,data))
 seal('cv.finish',['cv.open','cv.grade'])
