from nn import *
import keras,gc,json
from keras import layers as l
def data(v):
    X=D[CAL].values.astype(float)/[12,4,1,1];pid=(D.plant_id_encoded.values/1491)[:,None];G=D[LAG+ROL].values;r=D.rolling_mean_12.values
    tr=(D.year<=2018).values;ix,w=seqs(D,0 if v=='orig' else 1);yr=D.year.values[ix]
    if v in('orig','glob'):
        Lg=np.log1p(G);mu,s=Lg[tr].mean(0),Lg[tr].std(0);F_=np.c_[X,pid,(Lg-mu)/s].astype('f4');L=np.log1p(D.y.values);m,sd=L[tr].mean(),L[tr].std()
        t=((L[ix]-m)/sd).astype('f4');inv=lambda p:np.maximum(np.expm1(p*sd+m),0);return F_,w,ix,yr,t,inv,None
    ref=np.log(r[ix]+10);F_=np.c_[X,np.log(G+10)].astype('f4');t=(np.log(D.y.values[ix]+10)-ref).astype('f4');s=t[yr<=2018].std();t=t/s
    return F_,w,ix,yr,t,(lambda p:np.maximum(np.exp(p*s+ref_(p))-10,0)),ref
def net(n,nf):
    i=keras.Input((24,nf))
    if n=='cnnlstm': x=l.Conv1D(64,3,padding='causal',activation='relu')(i);x=l.Conv1D(32,3,padding='causal',activation='relu')(x);x=l.Dropout(.2)(x);x=l.LSTM(64)(x)
    else: R=l.LSTM if n=='lstm' else l.GRU;x=R(128,return_sequences=True)(i);x=l.Dropout(.2)(x);x=R(64)(x)
    x=l.Dropout(.2)(x);x=l.Dense(64,activation='relu')(x);m=keras.Model(i,l.Dense(1)(x))
    m.compile(keras.optimizers.AdamW(1e-3,weight_decay=1e-5,clipnorm=1.),keras.losses.Huber());return m
class Seq(keras.utils.PyDataset):
    def __init__(s,F_,w,t,ref,sh,bs=512): super().__init__();s.F,s.w,s.t,s.r,s.sh,s.b=F_,w,t,ref,sh,bs;s.o=np.arange(len(t));s.g=np.random.default_rng(42);s.on_epoch_end()
    def __len__(s): return -(-len(s.t)//s.b)
    def on_epoch_end(s):
        if s.sh: s.g.shuffle(s.o)
    def __getitem__(s,k):
        j=s.o[k*s.b:(k+1)*s.b];X=s.F[s.w[j]]
        if s.r is not None:
            X=X.copy();X[:,:,4:]-=s.r[j][:,None,None];lv=np.broadcast_to(((s.r[j]-7.5)/2.5)[:,None,None],(len(j),24,1));X=np.concatenate([X,lv],2)
        return X.astype('f4'),s.t[j]

def run(tag,n,trm,vam,tem,seed=42,v='norm'):
    f=f'res/{tag}.csv'
    if os.path.exists(f): return
    global ref_
    keras.utils.set_random_seed(seed);F_,w,ix,yr,t,inv,ref=data(v);g=dict(yr=yr,fold=D.EIA_ID.map(FO).values[ix])
    S=dict(tr=trm(**g),val=vam(**g),te=tem(**g));mq=lambda k,sh=False:Seq(F_,w[S[k]],t[S[k]],ref[S[k]],sh,512 if sh else 4096)
    m=net(n,F_.shape[1]+1);T0=time.time();h=m.fit(mq('tr',True),validation_data=mq('val'),epochs=20,verbose=0,callbacks=[keras.callbacks.EarlyStopping(patience=2,restore_best_weights=True),keras.callbacks.ReduceLROnPlateau(factor=.5,patience=1)])
    R=[]
    for k in('val','te'):
        ref_=lambda p:ref[S[k]];p=inv(m.predict(mq(k),verbose=0)[:,0].astype(float));R.append(D.loc[ix[S[k]],['EIA_ID','Date','y']].assign(p=p,split=k))
        print(tag,k,len(p),{a:round(float(b),4) for a,b in met(R[-1].y.values,p).items()},len(h.history['loss']),round(time.time()-T0),flush=True)
    pd.concat(R).to_csv(f,index=False);m.save(f'res/{tag}.keras');del m;gc.collect()
ids=np.array(sorted(D.EIA_ID.unique()));rng_=np.random.default_rng(42);FO=dict(zip(rng_.permutation(ids),np.arange(len(ids))%5))
n=sys.argv[1]
for x in sys.argv[2:]:
    if x=='unseen':
        for f in range(5): run(f'un_{n}_{f}',n,lambda yr,fold:(yr<=2018)&(fold!=f),lambda yr,fold:((yr==2019)|(yr==2020))&(fold!=f),lambda yr,fold:(yr>=2021)&(fold==f))
    if x=='roll':
        for Y in range(2016,2019): run(f'ro_{n}_{Y}',n,lambda yr,fold:yr<Y-1,lambda yr,fold:yr==Y-1,lambda yr,fold:yr==Y)
    if x=='seeds':
        for s in(1,2): run(f'sd_{n}_{s}',n,lambda yr,fold:yr<=2018,lambda yr,fold:(yr==2019)|(yr==2020),lambda yr,fold:yr>=2021,seed=s)
