import sys;sys.path.insert(0,'.')
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt,numpy as np,pandas as pd
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({'font.family':'Liberation Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
T=pd.read_csv('res/T.csv',parse_dates=['Date']);Y=T.Actual
sv=lambda f,n:(f.savefig(f'b/{n}.png',dpi=300,bbox_inches='tight',pad_inches=.05),plt.close(f))
BL,OR,GR,GY='#1f5a99','#d1661f','#3a7d44','#777777'
# fig3
f,a=plt.subplots(1,2,figsize=(7.4,3.3),constrained_layout=True)
x=np.maximum(Y,1);y=np.maximum(T.ens,1);h=a[0].hexbin(x,y,xscale='log',yscale='log',gridsize=55,bins='log',cmap='Blues',mincnt=1);a[0].plot([1,4e6],[1,4e6],color='#b22222',lw=1,ls='--');a[0].set(xlabel='Actual (MWh, log scale)',ylabel='Ensemble forecast (MWh, log scale)',title='(a) All 35,781 test months');f.colorbar(h,ax=a[0],label='Plant-months')
for k,n,c,s in(('lag_1','Persistence',GY,':'),('lag_12','Seasonal naïve',GY,'--'),('xgb','XGBoost',OR,'-'),('rf','Random Forest',GR,'-'),('gru','GRU','#8a4fa3','-'),('ens','Ensemble',BL,'-')):
    r=(abs(Y-T[k]).groupby(T.EIA_ID).sum()/Y.groupby(T.EIA_ID).sum()).replace(np.inf,np.nan).dropna().sort_values()*100;a[1].plot(r,np.arange(1,len(r)+1)/len(r)*100,color=c,ls=s,label=n,lw=1.5)
a[1].set(xlim=(0,120),ylim=(0,100),xlabel='Plant-level WAPE (%)',ylabel='Share of plants (%)',title='(b) Error relative to plant output');a[1].legend(frameon=False,fontsize=8,loc='lower right');sv(f,'n3')
# shap
w=(.66847,.09352,.23653);z=[np.load(f'res/shap{i}.npz') for i in(0,1)];S=pd.concat([pd.read_csv(f'res/shapS{i}.csv') for i in(0,1)]);R=np.vstack([q['rf'] for q in z]);X=np.vstack([q['xgb'] for q in z]);g=np.load('res/shap_gru.npz');Q=g['gru'];E=w[0]*R+w[1]*X+w[2]*Q
F=['month','quarter','month_sin','month_cos','plant_id_encoded','lag_1','lag_3','lag_6','lag_12','rolling_mean_3','rolling_mean_6','rolling_mean_12','rolling_std_3']
cm=LinearSegmentedColormap.from_list('c',['#1e88e5','#8e44ad','#e5114d']);rng=np.random.default_rng(0);o=np.argsort(abs(E).mean(0))
f,a=plt.subplots(1,4,figsize=(7.6,4.1),sharey=True,constrained_layout=True)
sl=lambda v:np.sign(v)*np.log10(1+abs(v)/10)
for ax,V,t in zip(a,(R,X,Q,E),('(a) Random Forest','(b) XGBoost','(c) GRU','(d) Ensemble')):
    for r,j in enumerate(o):
        c=S[F[j]].rank(pct=True);ax.scatter(sl(V[:,j]),r+rng.uniform(-.3,.3,len(S)),c=c,cmap=cm,s=3,lw=0,alpha=.8,rasterized=True)
    ax.axvline(0,color='#999',lw=.7);tk=[-1e5,-1e3,0,1e3,1e5];ax.set_xticks(sl(np.array(tk)),['-100k','','0','','100k'],fontsize=7.5);ax.set_title(t,fontsize=9);ax.set_xlabel('SHAP value (MWh,\nsymmetric log scale)',fontsize=8)
a[0].set_yticks(range(13),[F[j] for j in o],fontsize=8);sm=plt.cm.ScalarMappable(cmap=cm);cb=f.colorbar(sm,ax=a,shrink=.7,aspect=25);cb.set_ticks([0,1],labels=['Low','High']);cb.set_label('Feature value (rank)',fontsize=8);sv(f,'n5')
f,a=plt.subplots(1,3,figsize=(7.4,2.5),constrained_layout=True)
for ax,n,t in zip(a,('lag_1','lag_12','rolling_mean_12'),'abc'):
    j=F.index(n);ax.scatter(np.maximum(S[n],1),sl(E[:,j]),c=[{'Small':GR,'Medium':OR,'Large':BL}[c] for c in S.cls],s=5,lw=0,alpha=.7);ax.set_xscale('log');ax.axhline(0,color='#999',lw=.7);tk=np.array([-1e4,-1e2,0,1e2,1e4,1e6]);ax.set_yticks(sl(tk),['-10k','-100','0','100','10k','1M'],fontsize=7.5);ax.set_xlabel(f'{n} (MWh, log scale)',fontsize=8);ax.set_title(f'({t}) {n}',fontsize=9)
a[0].set_ylabel('Ensemble SHAP value\n(MWh, symmetric log)',fontsize=8)
for c,l in((GR,'Small'),(OR,'Medium'),(BL,'Large')): a[0].scatter([],[],c=c,s=14,label=l)
a[0].legend(frameon=False,fontsize=7.5,loc='upper left',handletextpad=.2);sv(f,'n6')
for n,V in(('rf',R),('xgb',X),('gru',Q),('ens',E)): q=abs(V).mean(0);print(n,[(F[j],round(100*q[j]/q.sum(),1)) for j in np.argsort(-q)[:7]])
