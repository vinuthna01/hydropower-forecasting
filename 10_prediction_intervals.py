from common import *
# needs OOF residuals 2013-2018, val, test
oof=pd.read_csv('res/oof.csv',parse_dates=['Date']);g=pd.concat([pd.read_csv(f'res/ro_gru_{y}.csv',parse_dates=['Date']).query("split=='te'") for y in(2016,2017,2018)]).rename(columns={'p':'gru'})[['EIA_ID','Date','gru']];oof=oof.merge(g,on=['EIA_ID','Date'],validate='1:1');print('oof',len(oof))
for y in(2016,2017,2018,0):
    z=oof if y==0 else oof[oof.Date.dt.year==y];c=['rf','xgb','lgbm','gru'];u,_=nnls(z[c].values,z.y.values);t=pd.read_csv('res/T.csv');print('roll',y,u.round(3),u.sum().round(3),met(t.Actual.values,t[c].values@u) if y==0 else '')
T=pd.read_csv('res/T.csv',parse_dates=['Date']);V=pd.read_csv('res/V.csv',parse_dates=['Date'])
w,_=nnls(V[['rf','xgb','gru']].values,V.Actual.values)
oof['p']=oof[['rf','xgb','gru']].values@w;oof=oof.merge(D[['EIA_ID','Date']+F],on=['EIA_ID','Date'])
V=V.merge(D[['EIA_ID','Date']+[f for f in F if f not in V]],on=['EIA_ID','Date']);T=T.merge(D[['EIA_ID','Date']+[f for f in F if f not in T]],on=['EIA_ID','Date'])
V['p']=V.ens;T['p']=T.ens
# scale model: relative |resid| learnt from OOF
G=LAG+ROL+['month_sin','month_cos','p']
def lev(X): return np.maximum(X.rolling_mean_12,X.p.clip(lower=0)).values+10
oof['r']=abs(oof.y-oof.p)/lev(oof)
sm=lightgbm.LGBMRegressor(n_estimators=300,learning_rate=.03,num_leaves=31,min_child_samples=100,objective='l1',random_state=42,n_jobs=2,verbose=-1)
def rel(X): l=lev(X);Z=pd.DataFrame({f:X[f]/l for f in LAG+ROL});Z['lv']=np.log(l);Z['ms']=X.month_sin;Z['mc']=X.month_cos;Z['pp']=X.p/l;return Z
sm.fit(rel(oof),oof.r)
sV=np.maximum(sm.predict(rel(V)),.01)*lev(V);sT=np.maximum(sm.predict(rel(T)),.01)*lev(T)
# quantile regression on same features, trained <=2018, target/level
tr=D[D.year<=2018]
def qfit(a):
    m=lightgbm.LGBMRegressor(objective='quantile',alpha=a,n_estimators=300,learning_rate=.05,num_leaves=63,min_child_samples=50,random_state=42,n_jobs=2,verbose=-1)
    def rz(X): l=X.rolling_mean_12.values+10;Z=pd.DataFrame({f:X[f]/l for f in LAG+ROL});Z['lv']=np.log(l);Z['ms']=X.month_sin;Z['mc']=X.month_cos;return Z,l
    Z,l=rz(tr);m.fit(Z,tr.y/l);o=[]
    for X in(V,T): Z,l=rz(X);o.append(m.predict(Z)*l)
    return o
yV,yT=V.Actual.values,T.Actual.values
def cq(s,lv): n=len(s);return np.quantile(s,min(1,np.ceil((n+1)*lv)/n),method='higher')
def ev(lo,hi,lv):
    lo=np.maximum(lo,0);c=(yT>=lo)&(yT<=hi);W=hi-lo;a=1-lv;sc=W+2/a*np.maximum(lo-yT,0)+2/a*np.maximum(yT-hi,0)
    return c,dict(PICP=100*c.mean(),MPIW=W.mean(),NMPIW=100*W.mean()/yT.mean(),medW=np.median(W),score=sc.mean(),above=100*(yT>hi).mean(),below=100*(yT<lo).mean())
res=[];cov={}
def mond(sV_,lv):
    q=np.zeros(len(T))
    for c in('Small','Medium','Large'): q[(T.cls==c).values]=cq(sV_[(V.cls==c).values],lv)
    return q
for lv in(.5,.6,.7,.8,.9,.95):
    q=cq(abs(yV-V.p.values),lv);A={}
    A['Split conformal, constant width']=(T.p-q,T.p+q)
    q=cq(abs(yV-V.p.values)/sV,lv);A['Split conformal, scaled width']=(T.p-q*sT,T.p+q*sT)
    q=mond(abs(yV-V.p.values)/sV,lv);A['Scaled, by plant size']=(T.p-q*sT,T.p+q*sT)
    if lv in(.8,.9):
        a=(1-lv)/2;lV,lT=qfit(a);hV,hT=qfit(1-a);A['Quantile regression (LightGBM)']=(pd.Series(lT),pd.Series(hT))
        q=cq(np.maximum(lV-yV,yV-hV)/(V.rolling_mean_12.values+10),lv);k=T.rolling_mean_12.values+10;A['Conformalized quantile regression']=(pd.Series(lT-q*k),pd.Series(hT+q*k))
    for n,(lo,hi) in A.items():
        c,m=ev(lo.values,hi.values,lv);res.append(dict(level=lv,method=n,**m))
        if lv==.9:
            cov[n]=c;W=hi.values-np.maximum(lo.values,0)
            b={f'cls {z}':(100*c[(T.cls==z)].mean(),100*W[T.cls==z].mean()/yT[T.cls==z].mean()) for z in('Small','Medium','Large')};b.update({z:100*c[(T.sea==z)].mean() for z in('DJF','MAM','JJA','SON')});pl=pd.Series(c).groupby(T.EIA_ID.values).mean();b['plants<80%']=100*(pl<.8).mean()
            print(n,{a:np.round(b_,1) for a,b_ in b.items()})
            if n=='Split conformal, scaled width': T['lo']=np.maximum(lo.values,0);T['hi']=hi.values
U=pd.read_csv('data/r/lstm_mc_dropout_uncertainty.csv',parse_dates=['Date']).merge(T[['EIA_ID','Date','cls','sea']],on=['EIA_ID','Date'])
for n,l,h in(('MC raw','Lower_90','Upper_90'),('MC scaled','Lower_90_calibrated','Upper_90_calibrated')):
    lo=U[l].clip(lower=0);hi=U[h];c=(U.Actual>=lo)&(U.Actual<=hi);W=hi-lo;sc=W+20*np.maximum(lo-U.Actual,0)+20*np.maximum(U.Actual-hi,0)
    print(n,'PICP',100*c.mean(),'MPIW',W.mean(),'NMPIW',100*W.mean()/U.Actual.mean(),'score',sc.mean(),{z:round(100*c[U.cls==z].mean(),1) for z in('Small','Medium','Large')},{z:round(100*c[U.sea==z].mean(),1) for z in('DJF','MAM','JJA','SON')})
pd.set_option('display.width',200);R=pd.DataFrame(res);print(R.round(1).to_string());R.to_csv('res/uq.csv',index=False);T.to_csv('res/T_uq.csv',index=False)
