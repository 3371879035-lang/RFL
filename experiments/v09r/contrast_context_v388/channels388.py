import numpy as np
FIELDS=[f'field{j}' for j in range(1,8)]+['flag0','flag1']+[f'default{j}' for j in range(4)]
BANK_NAMES=[v+'_'+f for v in ('first','second') for f in FIELDS]+[f'second_minus_first_field{j}' for j in range(1,8)]+[f'first_executed{j}' for j in range(4)]+['first_default_changed']
def bank(o,p,a):
    # two observed public states and a receipt from the FIRST, completed action only
    o=np.asarray(o,int).reshape(-1,10);p=np.asarray(p,int).reshape(-1,10);a=np.asarray(a,int).reshape(-1)
    def enc(s):return np.c_[s[:,1:8],s[:,8]&1,(s[:,8]>>1)&1,np.eye(4,dtype=int)[s[:,9]]]
    return np.c_[enc(o),enc(p),p[:,1:8]-o[:,1:8],np.eye(4,dtype=int)[a],a!=o[:,9]].astype(np.int16)
def side(bank,card):return ((bank[:,card['f']]>card['cut']) if card['sg']>0 else (bank[:,card['f']]<=card['cut']))
def yval(b,z,g):return np.where(b&~z,-1,((z&~b)&g)!=0).astype(int)
def pick(v,al):return np.c_[np.zeros(len(v)),np.where(al,v,-np.inf)].argmax(1)-1
