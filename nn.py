import os;os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
from common import *
DLF=['month','quarter','month_sin','month_cos','plant_id_encoded']+LAG+ROL
def seqs(Z,incl):
    """windows of 24 rows per plant; incl=0 original (rows t-24..t-1), incl=1 corrected (rows t-23..t)"""
    ids=D.EIA_ID.values;st=np.r_[0,np.flatnonzero(ids[1:]!=ids[:-1])+1];en=np.r_[st[1:],len(ids)];ix=np.concatenate([np.arange(s+24,e) for s,e in zip(st,en)])
    return ix,ix[:,None]+np.arange(-24+incl,incl)
