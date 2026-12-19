import pandas as pd,numpy as np
from scipy.optimize import nnls
P='data/p/'
M=['rf','xgb','lgbm','lstm','gru','cnnlstm']
def rd(m,s):
    n={'lstm':'validation','gru':'validation','cnnlstm':'validation'}.get(m,'val') if s=='val' else s
    return pd.read_csv(f'{P}{m}_{n}.csv')
def wide(s,ms=M):
    b=None
    for m in ms:
        x=rd(m,s).rename(columns={'Prediction':m})
        if b is None: b=x[['EIA_ID','Date','Actual',m]]
        else: b=b.merge(x[['EIA_ID','Date',m]],on=['EIA_ID','Date'],validate='1:1')
    return b
def met(y,p):
    e=y-p;d=(abs(y)+abs(p))/2
    with np.errstate(all='ignore'): s=np.where(d>0,abs(e)/d,0)
    return dict(MAE=abs(e).mean(),RMSE=(e**2).mean()**.5,R2=1-(e**2).sum()/((y-y.mean())**2).sum(),sMAPE=100*s.mean(),Corr=np.corrcoef(y,p)[0,1])
