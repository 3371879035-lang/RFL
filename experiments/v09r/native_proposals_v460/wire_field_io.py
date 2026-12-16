from field460 import *
if __name__=='__main__':
    out=HERE/'wire_field';(out/'world').mkdir(parents=True);c=HERE/'run_30m_20261211'/'ck'/'start.pt'
    m=field_worker((0,0,str(out),str(c),'wire460_field',8));p.wr(out/'wire.json',m)
