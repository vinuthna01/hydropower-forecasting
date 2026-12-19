# permutation SHAP of the GRU for raw features; each feature is replaced in all 24 steps by that of a background window
import sys
src=open('5_train_networks.py').read().split('for job in sys.argv[1:]:')[0];exec(src)
X=D[F].values.astype('f4');ix,w=seqs(D,1);yr=D.year.values[ix];pos={k:i for i,k in enumerate(zip(D.EIA_ID.values[ix],D.Date.values[ix]))}
S=pd.concat([pd.read_csv(f'res/shapS{k}.csv',parse_dates=['Date']) for k in(0,1)]).reset_index(drop=True)
J=[F.index(f) for f in F if f!='plant_id_encoded'];C_=[F.index(f) for f in CAL];G_=[F.index(f) for f in LAG+ROL];r12=F.index('rolling_mean_12')
tr_=np.flatnonzero(yr<=2018);o=tr_[np.argsort(D.rolling_mean_12.values[ix[tr_]])];B=64;rg=np.random.default_rng(42);bg=o[((np.arange(B)+.5)/B*len(o)).astype(int)]
m=keras.models.load_model('res/nn_gru_norm.keras')
ref0=np.log(D.rolling_mean_12.values[ix]+10);s=(np.log(D.y.values[ix]+10)-ref0).astype('f4')[yr<=2018].std()
def f(W):
    r=np.log(W[:,-1,r12]+10);Z=np.concatenate([W[:,:,C_]/np.array([12,4,1,1],'f4'),np.log(W[:,:,G_]+10)-r[:,None,None],np.broadcast_to(((r-7.5)/2.5)[:,None,None],(len(W),24,1))],2).astype('f4')
    return np.maximum(np.exp(m.predict_on_batch(Z)[:,0].astype(float)*s+r)-10,0)
q=pd.read_csv('res/nn_gru_norm.csv',parse_dates=['Date']).set_index(['EIA_ID','Date']).p
fx=[];P=np.zeros((len(S),13));base=[]
for i,(e,d) in enumerate(zip(S.EIA_ID,S.Date.values)):
    k=pos[(e,d)];x=X[w[k]];L=[];OR=[]
    for b in bg[::1]:
        pm=rg.permutation(J);z=X[w[b]]
        for ordr in(pm,pm[::-1]):
            W=np.repeat(z[None],len(J)+1,0)
            for a,j in enumerate(ordr): W[a+1:,:,j]=x[:,j]
            L.append(W);OR.append(ordr)
    v=f(np.concatenate(L)).reshape(len(L),-1);fx.append(v[0,-1]);base.append(v[:,0].mean())
    for vv,ordr in zip(v,OR): P[i,ordr]+=np.diff(vv)/len(L)
    if i in(0,50,300): print(i,fx[-1],q[(e,d)],P[i].sum()+base[-1],flush=True)
np.savez('res/shap_gru.npz',gru=P,fx=fx,base=base);print('done',np.abs(np.array(fx)-[q[(e,d)] for e,d in zip(S.EIA_ID,S.Date)]).max())
