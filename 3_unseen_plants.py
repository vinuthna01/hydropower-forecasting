from common import *
ids=np.sort(D.EIA_ID.unique());rng=np.random.default_rng(42);fold=dict(zip(rng.permutation(ids),np.arange(len(ids))%5))
D['fold']=D.EIA_ID.map(fold);G=[x for x in F if x!='plant_id_encoded'];R=[]
for k in range(5):
    tr=D[(D.year<=2018)&(D.fold!=k)];te=D[(D.year>=2021)&(D.fold==k)];o=te[['EIA_ID','Date','y','fold']].copy()
    for n in('rf','xgb'): o[n]=fp(n,tr,te,G)
    R.append(o);print(k,len(te),met(o.y.values,.8960*o.rf.values+.0832*o.xgb.values),flush=True)
pd.concat(R).to_csv('res/unseen.csv',index=False)
