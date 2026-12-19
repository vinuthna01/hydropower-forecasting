import os;os.environ['TF_CPP_MIN_LOG_LEVEL']='3'
exec(open('14_cleaning_and_reproduction.py').read().split("import tensorflow as tf;")[0])
import tensorflow as tf
def f(x):
    for a in m.layers[1:]: x=a(x,training=True) if 'Dropout' in type(a).__name__ or 'LSTM' in type(a).__name__ else a(x)
    return x
q=[]
for _ in range(50): q.append(inv(np.concatenate([f(Xt[i:i+6000]).numpy() for i in range(0,len(Xt),6000)])))
q=np.stack(q);U=pd.read_csv('data/r/lstm_mc_dropout_uncertainty.csv',parse_dates=['Date']);a=D.loc[te,['EIA_ID','Date']].assign(mu=q.mean(0),sd=q.std(0)).merge(U,on=['EIA_ID','Date'])
print('MC',met(a.Actual.values,a.mu.values),'saved',met(a.Actual.values,a.Mean_Prediction.values),'corr',np.corrcoef(a.mu,a.Mean_Prediction)[0,1],'ratio',(a.mu/a.Mean_Prediction).median(),'sd ratio',(a.sd/a.Std).median())
