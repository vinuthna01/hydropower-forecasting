import joblib,warnings,time,sys;warnings.filterwarnings('ignore')
from load import *
from sklearn.base import clone
_d=pd.read_csv(P+'RectifHyd_Featured.csv');_d['Date']=pd.to_datetime(_d.Date);_d['month']=_d.Date.dt.month
D=_d.sort_values(['EIA_ID','Date']).reset_index(drop=True);D['y']=D.target_MWh
CAL=['month','quarter','month_sin','month_cos'];LAG=['lag_1','lag_3','lag_6','lag_12'];ROL=['rolling_mean_3','rolling_mean_6','rolling_mean_12','rolling_std_3']
F=CAL+['plant_id_encoded']+LAG+ROL
import xgboost,lightgbm
from sklearn.ensemble import RandomForestRegressor
def mk(n):
    if n=='rf': return RandomForestRegressor(n_estimators=300,max_depth=20,min_samples_split=5,min_samples_leaf=2,max_features='sqrt',random_state=42,n_jobs=2)
    if n=='xgb': return xgboost.XGBRegressor(objective='reg:squarederror',n_estimators=287,max_depth=6,learning_rate=0.014558434397302327,colsample_bytree=0.6638760883770638,subsample=0.8200698061557122,min_child_weight=3,reg_alpha=0.0023276090021222065,reg_lambda=0.0010512075136082976,random_state=42,n_jobs=2)
    return lightgbm.LGBMRegressor(n_estimators=395,num_leaves=103,max_depth=10,learning_rate=0.01080386201818441,colsample_bytree=0.6898868140480351,subsample=0.8246601471416304,min_child_samples=32,reg_alpha=0.0017465963219869829,reg_lambda=2.4922016404063263,random_state=42,n_jobs=2,verbose=-1)
def fp(n,tr,te,f): 
    m=mk(n);m.fit(tr[f],tr.y);return m.predict(te[f])
