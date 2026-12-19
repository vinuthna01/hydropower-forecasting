import sys;sys.path.insert(0,'.')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt,numpy as np,pandas as pd
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
T=pd.read_csv('res/T.csv',parse_dates=['Date']);Y=T.Actual
sv=lambda f,n:(f.savefig(f'b/{n}.png',dpi=300,bbox_inches='tight',pad_inches=.05),plt.close(f))
BL,OR,GR,GY='#1f5a99','#d1661f','#3a7d44','#777777'
# fig4
C=pd.read_csv('res/corr.csv',index_col=0);L=['RF','XGB','LGBM','LSTM','GRU','CNN-\nLSTM']
f,a=plt.subplots(1,2,figsize=(7.4,3.1),constrained_layout=True,gridspec_kw={'width_ratios':[1,1.15]})
a[0].imshow(C.values,cmap='Blues',vmin=0,vmax=1.15);a[0].set_xticks(range(6),L,fontsize=8);a[0].set_yticks(range(6),L,fontsize=8);a[0].set_title('(a) Correlation of test errors')
for s in a[0].spines.values(): s.set_visible(False)
for i in range(6):
    for j in range(6): a[0].text(j,i,f'{C.values[i,j]:.2f}',ha='center',va='center',fontsize=8,color='white' if C.values[i,j]>.65 else 'black')
W={'2016': (0.476, 0, 0, 0.551), '2017': (0.651, 0, 0.045, 0.332), '2018': (0.279, 0.176, 0.109, 0.457), 'All': (0.457, 0, 0.115, 0.451)}
k=np.arange(len(W));b0=np.zeros(len(W))
for i,(n,c) in enumerate((('Random Forest',GR),('XGBoost',OR),('LightGBM','#b9a7d9'),('GRU','#8a4fa3'))): v=np.array([w[i] for w in W.values()]);a[1].bar(k,v,bottom=b0,color=c,label=n,width=.65,edgecolor='white',lw=.8);b0+=v
a[1].set_xticks(k,W);a[1].set(ylabel='NNLS weight',xlabel='Year used to fit the weights',title='(b) Weights in rolling yearly windows',ylim=(0,1.45));a[1].legend(frameon=False,ncol=2,fontsize=7.5,loc='upper center',columnspacing=1,handlelength=1.2);sv(f,'n4')
# calibration
q=pd.read_csv('res/uq.csv');f,a=plt.subplots(1,2,figsize=(7.4,3),constrained_layout=True)
for m,c,n in(('Split conformal, constant width',GY,'Constant width'),('Split conformal, scaled width',BL,'Scaled width')): s=q[q.method==m];a[0].plot(100*s.level,s.PICP,'o-',color=c,ms=4,label=f'Ensemble, {n.lower()}')
a[0].plot([45,100],[45,100],color='#b22222',ls='--',lw=1,label='Ideal');a[0].plot([90,90],[38.3,88.3],'^',color=OR,ms=6,label='LSTM dropout, raw and rescaled',ls='');a[0].set(xlabel='Nominal coverage (%)',ylabel='Empirical coverage (%)',title='(a) Calibration on 2021–2022',xlim=(45,100),ylim=(0,100));a[0].legend(frameon=False,fontsize=7.5,loc='lower left')
g=['Small','Medium','Large','DJF','MAM','JJA','SON'];A=[100, 99.9, 75.0, 90.7, 90.8, 92.5, 92.6];B=[90.4, 85.8, 84.4, 86.0, 89.1, 85.9, 86.6];k=np.array([0,1,2,3.5,4.5,5.5,6.5])
a[1].bar(k-.2,A,.38,color='#b5b5b5',label='Constant width');a[1].bar(k+.2,B,.38,color=BL,label='Scaled width');a[1].axhline(90,color='#b22222',ls='--',lw=1);a[1].set_xticks(k,g,fontsize=8);a[1].set(ylim=(60,108),ylabel='Coverage at 90% nominal (%)',title='(b) By plant size and season');a[1].legend(frameon=False,fontsize=7.5,ncol=2,loc='upper center');sv(f,'n7')
# examples
f,a=plt.subplots(1,3,figsize=(7.4,2.5),constrained_layout=True)
U=pd.read_csv('res/T_uq.csv',parse_dates=['Date'])
for ax,c,t in zip(a,('Small','Medium','Large'),'abc'):
    s=U[U.cls==c];z=s.groupby('EIA_ID').apply(lambda r:pd.Series({'w':abs(r.Actual-r.ens).sum()/max(r.Actual.sum(),1),'n':len(r)}));z=z[(z.n==24)&(z.w>0)];i=(z.w-z.w.median()).abs().idxmin();r=s[s.EIA_ID==i].sort_values('Date')
    ax.fill_between(r.Date,r.lo/1e3,r.hi/1e3,color=BL,alpha=.2,lw=0,label='90% interval');ax.plot(r.Date,r.ens/1e3,color=BL,lw=1.4,label='Ensemble');ax.plot(r.Date,r.Actual/1e3,color='black',lw=1.2,marker='o',ms=2.5,label='Actual');ax.set_title(f'({t}) {c}: {r.plant.iloc[0]}, {r.state.iloc[0]}',fontsize=8.5);ax.set_xticks(pd.to_datetime(['2021-01-01','2022-01-01','2022-12-01']),['Jan 21','Jan 22','Dec 22'],fontsize=8);ax.set_ylim(0);print(c,i,r.plant.iloc[0],z.w[i])
a[0].set_ylabel('Generation (GWh)');a[2].legend(frameon=False,fontsize=7.5);sv(f,'n8')
