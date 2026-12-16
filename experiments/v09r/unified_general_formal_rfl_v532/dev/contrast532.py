from onpolicy532 import collect
from mix532 import measure
from plant532 import jobs,dump,seal
if __name__=='__main__':
 data=collect('cv')
 dump('cv.grade',jobs(measure,data))
 seal('cv.finish',['cv.open','cv.grade'])
