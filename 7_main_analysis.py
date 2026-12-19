import json,itertools
from common import *
from scipy import stats
T=wide('test');V=wide('val')
for X,k in((T,'te'),(V,'val')):
    for n in('lstm','gru','cnnlstm'):
        X[n+'_old']=X[n];z=pd.read_csv(f'res/nn_{n}_norm.csv');z=z[z.split==k];q=X[['EIA_ID','Date']].merge(z,on=['EIA_ID','Date'],validate='1:1',how='left');assert q.p.notna().all();X[n]=q.p.values
for X in(T,V): X['Date']=pd.to_datetime(X.Date)
keep=['EIA_ID','Date','plant','state','month','quarter','year','recommended_data','RectifHyd_method','EIA_obs_freq','lag_1','lag_12','rolling_mean_12','rolling_std_3']
T=T.merge(D[keep],on=['EIA_ID','Date']);V=V.merge(D[keep],on=['EIA_ID','Date'])
w,_=nnls(V[M].values,V.Actual.values);O={}
for X in(T,V): X['ens']=X[M].values@w
tr=D[D.year<=2018];cl=tr.groupby(['EIA_ID','month']).y.mean().rename('clim')
T=T.merge(cl,on=['EIA_ID','month'],how='left');V=V.merge(cl,on=['EIA_ID','month'],how='left')
size=tr.groupby('EIA_ID').y.mean();q=size.quantile([1/3,2/3]).values;cls=pd.cut(size,[-1,*q,1e12],labels=['Small','Medium','Large']);print('terciles MWh/month',q)
for X in(T,V): X['cls']=X.EIA_ID.map(cls).astype(str);X['sea']=X.month.map(lambda m:'DJF' if m in(12,1,2) else 'MAM' if m<6 else 'JJA' if m<9 else 'SON')
sc=tr.assign(sn=(tr.y-tr.lag_12).abs()).groupby('EIA_ID').sn.mean()
T.to_csv('res/T.csv',index=False);V.to_csv('res/V.csv',index=False)
Y=T.Actual.values
def full(p):
    p=np.asarray(p);m=met(Y,p);e=pd.Series(abs(Y-p)).groupby(T.EIA_ID.values).mean();ms=(e/sc.reindex(e.index)).replace([np.inf],np.nan).dropna()
    m.update(WAPE=100*abs(Y-p).sum()/Y.sum(),macro=e.mean(),median=e.median(),MASE=ms.median());return m
tab=pd.DataFrame({n:full(T[n]) for n in['lag_1','lag_12','clim']+M+[m+'_old' for m in M[3:]]+['ens']}).T;print(tab.round(4));tab.to_csv('res/tab_main.csv')
print('\nby class');r=[]
for c in['Small','Medium','Large']:
    s=T[T.cls==c];
    for n in['lag_1','lag_12','xgb','rf','gru','ens']: r.append((c,n,s.EIA_ID.nunique(),met(s.Actual.values,s[n].values)['MAE'],100*abs(s.Actual-s[n]).sum()/s.Actual.sum(),met(s.Actual.values,s[n].values)['sMAPE'],met(s.Actual.values,s[n].values)['RMSE']))
r=pd.DataFrame(r,columns=['c','m','n','MAE','WAPE','sMAPE','RMSE']);print(r.round(2).to_string());r.to_csv('res/cls.csv',index=False)
r=[]
for c in['DJF','MAM','JJA','SON']:
    s=T[T.sea==c]
    for n in['lag_1','lag_12','rf','gru','ens']: a=met(s.Actual.values,s[n].values);r.append((c,n,a['MAE'],a['RMSE'],a['R2'],100*abs(s.Actual-s[n]).sum()/s.Actual.sum(),s.Actual.mean()))
r=pd.DataFrame(r,columns=['s','m','MAE','RMSE','R2','WAPE','mean']);print(r.round(3).to_string());r.to_csv('res/sea.csv',index=False)
# regimes: position of actual in plant-month history
h={k:np.sort(v.values) for k,v in tr.groupby(['EIA_ID','month']).y};pc=np.array([np.searchsorted(h.get(k,np.array([0.])),a,side='right')/max(1,len(h.get(k,[0]))) for k,a in zip(zip(T.EIA_ID,T.month),Y)])
T['reg']=np.where(pc<=.1,'dry',np.where(pc>=1,'wet','normal'));
for c in['dry','normal','wet']:
    s=T[T.reg==c];print(c,len(s),{n:(round(abs(s.Actual-s[n]).mean()),round(100*abs(s.Actual-s[n]).sum()/s.Actual.sum(),1),round((s[n]-s.Actual).mean())) for n in['lag_1','lag_12','rf','ens']})
# plants
A=pd.DataFrame({'i':T.EIA_ID,'a':abs(Y-T.ens),'s':(Y-T.ens)**2,'r':abs(Y-T.rf),'l1':abs(Y-T.lag_1),'l12':abs(Y-T.lag_12)});g=A.groupby('i').mean();ss=A.groupby('i').s.sum().sort_values(ascending=False)
top=ss.index[:10];m=~T.EIA_ID.isin(top);print('top10 share',ss[:10].sum()/ss.sum(),'without top10',met(Y[m],T.ens.values[m]),'RF',met(Y[m],T.rf.values[m]));print('plants ens<rf',(g.a<g.r).mean(),'ens<lag1',(g.a<g.l1).mean(),'ens<lag12',(g.a<g.l12).mean(),'rf<lag1',(g.r<g.l1).mean())
pr=T.groupby('EIA_ID').apply(lambda s:pd.Series({'r2':1-((s.Actual-s.ens)**2).sum()/max(((s.Actual-s.Actual.mean())**2).sum(),1e-9),'v':s.Actual.var()}));pr=pr[pr.v>0];print('plant R2 quantiles',pr.r2.quantile([.1,.25,.5,.75,.9]).round(3).tolist(),'share<0',(pr.r2<0).mean(),len(pr))
# measured months
print(T.groupby('EIA_obs_freq').apply(lambda s:pd.Series({'n':len(s),'MAE':abs(s.Actual-s.ens).mean(),'WAPE':100*abs(s.Actual-s.ens).sum()/s.Actual.sum()})))
# corr of errors
E_=pd.DataFrame({k:T[k]-Y for k in M});C=E_.corr();print(C.round(3));C.to_csv('res/corr.csv');print('spearman');print(E_.corr('spearman').round(2))
# ensemble ablation
print('ablation')
for c in[('rf',),('xgb',),('lgbm',),('rf','xgb'),('rf','lgbm'),('rf','lstm'),('rf','gru'),('rf','cnnlstm'),('rf','xgb','lgbm'),('rf','xgb','gru'),('lstm',),('gru',),('cnnlstm',),('lstm','gru','cnnlstm'),tuple(M)]:
    u,_=nnls(V[list(c)].values,V.Actual.values);print(c,u.round(3),{k:round(float(v),4) for k,v in met(Y,T[list(c)].values@u).items()})
print('mean all',met(Y,T[M].mean(axis=1).values));print('RF*0.97x only',nnls(V[['rf']].values,V.Actual.values)[0])
print('weights by window');
for a,b in[('2019-01','2019-06'),('2019-07','2019-12'),('2020-01','2020-06'),('2020-07','2020-12'),('2019-01','2019-12'),('2020-01','2020-12')]:
    s=V[(V.Date>=a)&(V.Date<=b+'-28')];u,_=nnls(s[M].values,s.Actual.values);print(a,b,u.round(3),u.sum().round(3),met(Y,T[M].values@u)['MAE'].round(1))
# nested selection
from sklearn.linear_model import Ridge,LinearRegression
a,b=V[V.year==2019],V[V.year==2020]
def cand(X,y,Z):
    o={'RF':Z.rf.values,'mean':Z[M].mean(axis=1).values};u,_=nnls(X[M].values,y);o['NNLS']=Z[M].values@u;o['OLS']=LinearRegression(fit_intercept=False).fit(X[M],y).predict(Z[M]);o['Ridge']=Ridge(alpha=1.0).fit(X[M],y).predict(Z[M]);o['XGB']=xgboost.XGBRegressor(n_estimators=200,max_depth=4,learning_rate=.05,random_state=42).fit(X[M],y).predict(Z[M]);return o
for k,p in cand(a,a.Actual,b).items(): print('sel2020',k,{x:round(float(v),3) for x,v in met(b.Actual.values,p).items()})
for k,p in cand(a,a.Actual,T).items(): print('test(w2019)',k,{x:round(float(v),3) for x,v in met(Y,p).items()})
# adaptive
for by in['sea','cls','month']:
    p=np.zeros(len(T))
    for c in V[by].unique():
        s=V[V[by]==c];u,_=nnls(s[M].values,s.Actual.values);k=(T[by]==c).values;p[k]=T[M].values[k]@u;
        if by!='month':print(by,c,u.round(3))
    print('adaptive',by,full(p))
# DL plantwise rescale
for k in['lstm','gru','cnnlstm','rf']:
    gg=V.groupby('EIA_ID');sl=(gg.apply(lambda s:(s[k]*s.Actual).sum()/max((s[k]**2).sum(),1e-9)));print('rescaled',k,{x:round(float(v),4) for x,v in met(Y,(T[k]*T.EIA_ID.map(sl)).values).items()})
