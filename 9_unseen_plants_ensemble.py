from load import *
T=pd.read_csv('res/T.csv',parse_dates=['Date']);V=pd.read_csv('res/V.csv');w,_=nnls(V[['rf','xgb','gru']].values,V.Actual.values)
U=pd.read_csv('res/unseen.csv',parse_dates=['Date']);g=pd.concat([pd.read_csv(f'res/un_gru_{k}.csv',parse_dates=['Date']).query("split=='te'") for k in range(5)]).rename(columns={'p':'gru_u'})[['EIA_ID','Date','gru_u']]
U=U.rename(columns={'rf':'rf_u','xgb':'xgb_u'}).merge(g,on=['EIA_ID','Date'],validate='1:1');U['ens_u']=U[['rf_u','xgb_u','gru_u']].values@w;T=T.merge(U.drop(columns='y'),on=['EIA_ID','Date'],validate='1:1');print(len(T),w)
g=T.EIA_ID!=6163
for c in('ens','ens_u','rf','rf_u','gru','gru_u','lag_1'):
    e=abs(T.Actual-T[c]);print(c,{k:round(float(v),4) for k,v in met(T.Actual.values,T[c].values).items()},'noGC',round(e[g].mean(),1),'GC',round(e[~g].mean()),'median',round(e.groupby(T.EIA_ID).mean().median(),1),{q:round(100*e[T.cls==q].sum()/T.Actual[T.cls==q].sum(),1) for q in('Small','Medium','Large')})
