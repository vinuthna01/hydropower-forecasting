import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'Liberation Sans'})
f,a=plt.subplots(figsize=(7.4,7.2));a.set_xlim(0,100);a.set_ylim(3,104);a.axis('off')
B,O,G,Y='#dce6f1','#fce9da','#e2efda','#fff2cc'
def box(x,y,w,h,t,c,fs=8.4):
    a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1',fc=c,ec='#333',lw=.9));L=t.split('\n');n=len(L)
    for i,l in enumerate(L): a.text(x+w/2,y+h/2+(n-1)*1.25-i*2.5,l,ha='center',va='center',fontsize=fs,fontweight='bold' if i==0 else 'normal')
def ar(x,y,u,v,ls='-'): a.annotate('',xy=(u,v),xytext=(x,y),arrowprops=dict(arrowstyle='-|>',color='#333',lw=1,ls=ls,shrinkA=0,shrinkB=0))
box(10,95,80,8,'RectifHyd data, 1,492 plants, 2002–2022\n375,896 plant-month records (RectifHyd 90.8%, EIA-923 9.2%)',B);ar(50,95,50,92)
box(10,84,80,8,'13 features per plant-month, past values only\ncalendar, cyclical month, plant ID, lags 1/3/6/12, rolling means 3/6/12, rolling SD 3',B);ar(50,84,50,81)
box(10,73,80,8,'Chronological split\ntraining 2002–2018 | validation 2019–2020 | test 2021–2022',B)
xs=[2,18.6,35.2,51.8,68.4,85];nm=['Random\nForest','XGBoost','LightGBM','GRU','CNN-LSTM','LSTM'];a.plot([8.5,91.5],[70.5,70.5],color='#333',lw=1);a.plot([50,50],[73,70.5],color='#333',lw=1)
for x,n in zip(xs,nm):
    ar(x+6.5,70.5,x+6.5,67);a.add_patch(FancyBboxPatch((x,60.5),13,6.5,boxstyle='round,pad=0,rounding_size=1',fc=O,ec='#333',lw=.9));a.text(x+6.5,63.75,n,ha='center',va='center',fontsize=8.4,fontweight='bold');ar(x+6.5,60.5,x+6.5,56)
box(2,47,96,9,'NNLS stacking, weights fitted on 2019–2020\nRandom Forest 0.668 | XGBoost 0.094 | GRU 0.237 | other three models 0',G)
box(2,33,68,8,'Final ensemble forecast for 2021–2022\n0.668 × Random Forest + 0.094 × XGBoost + 0.237 × GRU',G);ar(36,47,36,41)
a.plot([98,99.6,99.6],[63.75,63.75,37],color='#333',lw=1,ls='--');ar(99.6,37,98,37)
box(76,33,22,8,'First LSTM\nMonte Carlo Dropout',O)
box(2,17,21.5,11,'Accuracy\nbaselines, plant size,\nseason, bootstrap',Y);box(25.25,17,21.5,11,'Explanation\nSHAP for members\nand ensemble',Y);box(48.5,17,21.5,11,'Intervals\nconformal, calibrated\non 2019–2020',Y)
for x in(12.75,36,59.25): ar(x,33,x,28)
box(76,17,22,11,'Comparison only\nraw and rescaled\ncoverage',Y);ar(87,33,87,28);ar(76,22.5,70,22.5,'--')
box(2,4,96,8,'Additional checks (members retrained)\nfeature ablation | rolling-origin stacking | five-fold test on unseen plants',B);a.plot([50,50],[17,17],lw=0);ar(50,17,50,12) if 0 else None
f.savefig('b/n2.png',dpi=300,bbox_inches='tight',pad_inches=.05)
