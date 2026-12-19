from common import *
import os
tr=D[D.year<=2018];te=D[D.year>=2021]
sets={'E1':CAL,'E2':CAL+LAG,'E3':CAL+ROL,'E4':CAL+LAG+ROL,'E5':F}
o=te[['EIA_ID','Date','y']].copy()
for k,f in sets.items():
    for n in('rf','xgb'):
        t=time.time();o[f'{k}_{n}']=fp(n,tr,te,f);print(k,n,round(time.time()-t),{a:round(float(b),4) for a,b in met(o.y.values,o[f'{k}_{n}'].values).items()},flush=True)
        o.to_csv("res/abl.csv",index=False)
