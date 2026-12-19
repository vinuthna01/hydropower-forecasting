from nn import *
import keras
from sklearn.preprocessing import MinMaxScaler
r=pd.read_csv('/mnt/user-data/uploads/Downloads/RectifHyd_v1.3.csv');print('raw',r.shape,r.EIA_ID.nunique(),'dups',r.duplicated().sum(),'dup key',r.duplicated(['EIA_ID','year','month']).sum())
y=np.where(r.recommended_data=='RectifHyd',r.RectifHyd_MWh,r.EIA_MWh);print('nan',np.isnan(y).sum(),'neg',(y<0).sum(),'neg plants',r.EIA_ID[y<0].nunique());k=r[y>=0];print('kept',len(k),'minus 12/plant',len(k)-12*k.EIA_ID.nunique(),'min months',k.groupby('EIA_ID').size().min())
L=np.log1p(D.y.values);tr=(D.year<=2018).values
fs=MinMaxScaler().fit(D.loc[tr,DLF]);Z=fs.transform(D[DLF]).astype('f4');ts=MinMaxScaler().fit(L[tr,None])
ix,w=seqs(Z,0);yr=D.year.values[ix];te=ix[yr>=2021];Xt=Z[w[yr>=2021]];print(Xt.shape)
m=keras.models.load_model('data/m/lstm.keras')
inv=lambda p:np.expm1(ts.inverse_transform(np.clip(p,0,1).reshape(-1,1)))[:,0]
p=inv(m.predict(Xt,batch_size=4096,verbose=0));S=rd('lstm','test');S['Date']=pd.to_datetime(S.Date);a=D.loc[te,['EIA_ID','Date']].assign(p=p).merge(S,on=['EIA_ID','Date']);print('det reproduces',abs(a.p-a.Prediction).max(),met(a.Actual.values,a.p.values))
import tensorflow as tf;tf.random.set_seed(1);f=tf.function(lambda x:m(x,training=True));q=[]
t=time.time()
for _ in range(50): q.append(inv(np.concatenate([f(Xt[i:i+4096]).numpy() for i in range(0,len(Xt),4096)])))
q=np.stack(q);U=pd.read_csv('data/r/lstm_mc_dropout_uncertainty.csv',parse_dates=['Date']);a=D.loc[te,['EIA_ID','Date']].assign(mu=q.mean(0),sd=q.std(0)).merge(U,on=['EIA_ID','Date']);print('MC mean same model?',met(a.Actual.values,a.mu.values),np.corrcoef(a.mu,a.Mean_Prediction)[0,1],(a.mu/a.Mean_Prediction).median(),time.time()-t)
