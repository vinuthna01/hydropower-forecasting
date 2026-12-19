from common import *
import shap,sys
k=int(sys.argv[1]);T=pd.read_csv('res/T.csv',parse_dates=['Date'])[['EIA_ID','Date','cls','ens','rf','xgb']].merge(D[['EIA_ID','Date','y']+F],on=['EIA_ID','Date'])
S=pd.concat([T[T.cls==c].sample(200,random_state=42) for c in('Small','Medium','Large')]).sample(frac=1,random_state=1).reset_index(drop=True).iloc[k::2]
rf=joblib.load('data/m/random_forest.pkl');a=shap.TreeExplainer(rf).shap_values(S[F].values,check_additivity=False);b=shap.TreeExplainer(joblib.load('data/m/xgboost.pkl')).shap_values(S[F])
np.savez(f'res/shap{k}.npz',rf=a,xgb=b);S.to_csv(f'res/shapS{k}.csv',index=False)
