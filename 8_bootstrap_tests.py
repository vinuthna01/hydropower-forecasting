import pandas as pd,numpy as np
from scipy import stats
T=pd.read_csv('res/T.csv',parse_dates=['Date']);Y=T.Actual.values
W1=.97570328
rng=np.random.default_rng(42)
def boot(a,b,B=5000,tag=''):
    ea,eb=abs(Y-a),abs(Y-b);x=pd.DataFrame({'i':T.EIA_ID,'t':(T.Date.dt.year-2021)*12+T.Date.dt.month-1,'d':eb-ea,'a':ea,'b':eb,'sa':(Y-a)**2,'sb':(Y-b)**2,'n':1.})
    x['blk']=x.t//6;st=T.state.values
    g=x.groupby(['i','blk'])[['d','a','b','sa','sb','n']].sum().unstack(fill_value=0)
    G=np.stack([g[c].values for c in['a','b','sa','sb','n']],-1) # plants x blocks x5
    N,K,_=G.shape
    def s(Z): a_,b_,sa,sb,n=Z.T;return np.c_[(b_-a_)/n,np.sqrt(sb/n)-np.sqrt(sa/n)]
    pt=s(G.sum((0,1))[None])[0]
    R=[];R2=[];R3=[]
    for _ in range(B):
        p=rng.integers(0,N,N);k=rng.integers(0,K,(N,K));R.append(G[p[:,None],k].sum((0,1)))
        k=rng.integers(0,K,K);R3.append(G[p][:,k].sum((0,1)))
    S=pd.Series(st,index=T.EIA_ID).groupby(level=0).first().reindex(g.index).values;us,inv=np.unique(S,return_inverse=True);H=np.zeros((len(us),5));np.add.at(H,inv,G.sum(1))
    for _ in range(B): R2.append(H[rng.integers(0,len(us),len(us))].sum(0))
    for nm,r in(('hier plant+block',R),('plant x common time block',R3),('state',R2)):
        q=s(np.array(r));lo,hi=np.percentile(q,[2.5,97.5],axis=0);p=2*np.minimum((q<=0).mean(0),(q>=0).mean(0))
        print(tag,nm,'dMAE %.1f [%.1f, %.1f] p=%.4f | dRMSE %.1f [%.1f, %.1f] p=%.4f'%(pt[0],lo[0],hi[0],p[0],pt[1],lo[1],hi[1],p[1]))
    return x
x=boot(T.ens.values,T.rf.values,tag='ens vs rf')
m=x.groupby('i').d.agg(['mean','var','size']);n0=m['size'].mean();msb=(m['size']*(m['mean']-x.d.mean())**2).sum()/(len(m)-1);msw=((m['size']-1)*m['var']).sum()/(m['size']-1).sum();print('ICC',(msb-msw)/(msb+(n0-1)*msw))
print('naive t',stats.ttest_rel(x.b,x.a));w=stats.wilcoxon(x.b,x.a,method='approx');print('wilcoxon',w,w.zstatistic);print('cluster t',stats.ttest_1samp(m['mean'],0),'plant wilcoxon',stats.wilcoxon(m['mean']),'median diff',m['mean'].median(),'share',(m['mean']>0).mean())
d=x.groupby('t').d.mean();L=3;u=d-d.mean();v=(u**2).mean()+2*sum((1-l/(L+1))*(u.values[l:]*u.values[:-l]).mean() for l in range(1,L+1));z=d.mean()/np.sqrt(v/24);z*=np.sqrt((24+1-2)/24);print('DM monthly',z,2*stats.t.sf(abs(z),23))
boot(T.ens.values,T.lag_1.values,tag='ens vs lag1');boot(T.ens.values,T.lag_12.values,tag='ens vs lag12');boot(T.ens.values,W1*T.rf.values,tag='ens vs scaled rf');boot(W1*T.rf.values,T.rf.values,tag='scaled rf vs rf')

boot(T.ens.values,T.gru.values,tag='ens vs gru');boot(T.ens.values,T.lstm.values,tag='ens vs lstm');boot(T.lstm.values,T.rf.values,tag='lstm vs rf');boot(T.gru.values,T.rf.values,tag='gru vs rf')
