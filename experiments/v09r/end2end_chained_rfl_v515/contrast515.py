from onpolicy515 import collect
from mix515 import measure
from plant515 import jobs,dump,seal
if __name__=='__main__':
 data=collect('cv')
 dump('cv.grade',jobs(measure,data))
 seal('cv.finish',['cv.open','cv.grade'])
