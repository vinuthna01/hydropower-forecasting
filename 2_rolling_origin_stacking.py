from common import *
# rolling origin
R=[]
for Y in range(2013,2019):
    tr=D[D.year<Y];te=D[D.year==Y];o=te[['EIA_ID','Date','y']].copy()
    t=time.time()
    for n in('rf','xgb','lgbm'): o[n]=fp(n,tr,te,F)
    R.append(o);w,_=nnls(o[['rf','xgb','lgbm']].values,o.y.values);print(Y,w.round(3),w.sum().round(3),round(time.time()-t),flush=True)
pd.concat(R).to_csv('res/oof.csv',index=False)
