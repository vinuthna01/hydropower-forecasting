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
for job in sys.argv[1:]:
    n,v=job.split(':');f=f'res/nn_{n}_{v}.csv'
    if os.path.exists(f): continue
    keras.utils.set_random_seed(42);F_,w,ix,yr,t,inv,ref=data(v);S={k:m for k,m in(('tr',yr<=2018),('val',(yr==2019)|(yr==2020)),('te',yr>=2021))}
    mk_=lambda k,sh=False:Seq(F_,w[S[k]],t[S[k]],None if ref is None else ref[S[k]],sh,512 if sh else 4096)
    m=net(n,F_.shape[1]+(ref is not None));T0=time.time()
    h=m.fit(mk_('tr',True),validation_data=mk_('val'),epochs=20,verbose=0,callbacks=[keras.callbacks.EarlyStopping(patience=4,restore_best_weights=True),keras.callbacks.ReduceLROnPlateau(factor=.5,patience=2),keras.callbacks.LambdaCallback(on_epoch_end=lambda e,g:print(job,e,round(g['loss'],5),round(g['val_loss'],5),round(time.time()-T0),flush=True))])
    R=[]
    for k in('val','te'):
        ref_=lambda p:ref[S[k]];p=inv(m.predict(mk_(k),verbose=0)[:,0].astype(float));o=D.loc[ix[S[k]],['EIA_ID','Date','y']].assign(p=p,split=k);R.append(o);print(job,k,{a:round(float(b),4) for a,b in met(o.y.values,p).items()},'slope',np.polyfit(p,o.y,1)[0],flush=True)
    pd.concat(R).to_csv(f,index=False);m.save(f'res/nn_{n}_{v}.keras');del m;gc.collect()
