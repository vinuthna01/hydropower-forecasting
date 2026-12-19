from common import *
# plant-wise normalised target and level features (by rolling_mean_12) ; tree models
l=D.rolling_mean_12.values+10
N=D.copy()
for f in LAG+ROL: N[f]=N[f]/l
N['lv']=np.log(l);N['y']=D.y/l;G=CAL+['plant_id_encoded','lv']+LAG+ROL
tr=N[N.year<=2018];te=N[N.year>=2021];o=te[['EIA_ID','Date']].copy();o['y']=D.y[te.index];L=l[te.index]
for n in('rf','xgb','lgbm'):
    o[n]=fp(n,tr,te,G)*L;e=abs(o.y-o[n]);print(n,{a:round(float(b),4) for a,b in met(o.y.values,o[n].values).items()},'median',e.groupby(o.EIA_ID).mean().median(),flush=True)
o.to_csv('res/norm.csv',index=False)
