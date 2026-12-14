# Learned baselines: B4 bit-autoencoder (deep, one-class, seeds 0-9 x 4 folds); B5 LightGBM (supervised, leave-one-attack-type-out, budgeted 32 trees depth<=4)
import sys,time,numpy as np,pandas as pd,torch,torch.nn as nn,lightgbm as lgb
sys.path.insert(0,'/workspace/q1_experiments/E2'); from e2_common import *; from e2_metrics import *; from e2_oneclass import prep,NID
torch.set_num_threads(6)
T0=time.time()
P={}; D={}
for n in AMB: D[n]=load(n,'ambient'); P[n]=prep(D[n])
for n in ATK: D[n]=load(n,'attacks'); P[n]=prep(D[n])
print('prep',time.time()-T0,flush=True)
def mu_of(names):
    s=np.zeros(NID); c=np.zeros(NID)
    for n in names:
        p=P[n]; nf=~p['first']; s+=np.bincount(p['id'][nf],weights=p['dt'][nf],minlength=NID); c+=np.bincount(p['id'][nf],minlength=NID)
    return np.where(c>0,s/np.maximum(c,1),np.nan), c>0
def logratio(p,mu,kn):
    ids=p['id']; r=np.log(np.maximum(p['dt'],1e-7)/mu[ids]); r[p['first']|~kn[ids]]=0; return np.clip(np.nan_to_num(r),-8,8).astype(np.float32)
def tab(p,mu,kn):
    ids=p['id']; X=np.column_stack([ids,logratio(p,mu,kn),p['b'],p['db'],np.minimum(p['run'],1000),np.unpackbits(p['xr'],axis=1).sum(1),kn[ids]]).astype(np.float32)
    o=p['o']; Xt=np.empty_like(X); Xt[o]=X; return Xt   # time order
class AE(nn.Module):
    def __init__(s,nemb):
        super().__init__(); s.e=nn.Embedding(nemb,8); s.enc=nn.Sequential(nn.Linear(137,32),nn.ReLU(),nn.Linear(32,8),nn.ReLU()); s.dec=nn.Sequential(nn.Linear(16,32),nn.ReLU(),nn.Linear(32,128))
    def forward(s,bits,lr,ix):
        e=s.e(ix); z=s.enc(torch.cat([bits,lr[:,None],e],1)); return s.dec(torch.cat([z,e],1))
def ae_inputs(p,mu,kn,idmap,a,b):
    ids=p['id'][a:b]; bits=np.concatenate([np.unpackbits(p['b'][a:b].astype(np.uint8),axis=1),np.unpackbits(p['xr'][a:b],axis=1)],1).astype(np.float32)
    ix=idmap[ids]; return torch.from_numpy(bits),torch.from_numpy(logratio(p,mu,kn)[a:b]),torch.from_numpy(ix)
def ae_score(model,p,mu,kn,idmap):
    n=len(p['id']); out=np.zeros(n,np.float32); bce=nn.BCEWithLogitsLoss(reduction='none')
    with torch.no_grad():
        for a in range(0,n,200000):
            bits,lr,ix=ae_inputs(p,mu,kn,idmap,a,a+200000); out[a:a+200000]=bce(model(bits,lr,ix),bits).sum(1).numpy()
    w=np.empty(n,np.float32); w[p['o']]=out; return w
rows=[]; amb=[]
for k in range(4):
    sp=fold_split(k); mu,kn=mu_of(sp['train']); idmap=np.zeros(NID,np.int64); kid=np.where(kn)[0]; idmap[kid]=np.arange(1,len(kid)+1)
    # training sample: 400k frames from train ambient
    rng0=np.random.default_rng(1234+k); parts=[]
    tot=sum(len(P[n]['id']) for n in sp['train'])
    for n in sp['train']:
        m=len(P[n]['id']); sel=np.sort(rng0.choice(m,int(400000*m/tot),replace=False)); parts.append((n,sel))
    for seed in (range(10) if k==0 else [0]):
        torch.manual_seed(seed); np.random.seed(seed); model=AE(len(kid)+1); opt=torch.optim.Adam(model.parameters(),1e-3); bce=nn.BCEWithLogitsLoss()
        Bs=[];Ls=[];Is=[]
        for n,sel in parts:
            p=P[n]; ids=p['id'][sel]
            Bs.append(np.concatenate([np.unpackbits(p['b'][sel].astype(np.uint8),axis=1),np.unpackbits(p['xr'][sel],axis=1)],1).astype(np.float32)); Ls.append(logratio(p,mu,kn)[sel]); Is.append(idmap[ids])
        Bt=torch.from_numpy(np.concatenate(Bs)); Lt=torch.from_numpy(np.concatenate(Ls)); It=torch.from_numpy(np.concatenate(Is))
        g=torch.Generator().manual_seed(seed)
        for ep in range(4):
            perm=torch.randperm(len(Bt),generator=g)
            for a in range(0,len(Bt),1024):
                ii=perm[a:a+1024]; opt.zero_grad(); loss=bce(model(Bt[ii],Lt[ii],It[ii]),Bt[ii]); loss.backward(); opt.step()
        model.eval(); tau=max(float(ae_score(model,P[n],mu,kn,idmap).max()) for n in sp['val'])
        for n in sp['test']+(ROAD if PROTO=='dyno' else []): amb.append(dict(fold=k,seed=seed,capture=n,road_xdomain=(PROTO=='dyno' and n in ROAD),detector='B4_bit_autoencoder',tau=tau,**eval_ambient(D[n],ae_score(model,P[n],mu,kn,idmap),tau)))
        for n in ATK: rows.append(dict(fold=k,seed=seed,capture=n,type=attack_type(n),masq=bool(ATK_META[n]['modified']),detector='B4_bit_autoencoder',tau=tau,heldout=None,**eval_attack(D[n],ATK_META[n],ae_score(model,P[n],mu,kn,idmap),tau)))
        print('AE fold',k,'seed',seed,round(float(loss.detach()),3),time.time()-T0,flush=True)
nparams=sum(q.numel() for q in model.parameters())
# LightGBM LOAO
TYPES=sorted({attack_type(n) for n in ATK if ATK_META[n]['injection_interval'] is not None})
for k in range(4):
    sp=fold_split(k); mu,kn=mu_of(sp['train'])
    XA=np.concatenate([tab(P[n],mu,kn) for n in sp['train']]); rng=np.random.default_rng(99+k); XA=XA[rng.choice(len(XA),1000000,replace=False)]
    XV=[tab(P[n],mu,kn) for n in sp['val']]; XT={n:tab(P[n],mu,kn) for n in sp['test']+(ROAD if PROTO=='dyno' else [])}; XK={n:tab(P[n],mu,kn) for n in ATK}
    for ho in TYPES:
        tr=[n for n in ATK if ATK_META[n]['injection_interval'] is not None and attack_type(n)!=ho]
        X=np.concatenate([XA]+[XK[n] for n in tr]); y=np.concatenate([np.zeros(len(XA))]+[D[n]['y'] for n in tr])
        for seed in (range(10) if k==0 else [0]):
            clf=lgb.LGBMClassifier(n_estimators=32,max_depth=4,num_leaves=15,learning_rate=0.2,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,random_state=seed,verbose=-1,n_jobs=6)
            clf.fit(X,y,categorical_feature=[0])
            f=lambda Z: clf.predict_proba(Z,raw_score=True)
            tau=max(float(f(Z).max()) for Z in XV)
            for n in XT: amb.append(dict(fold=k,seed=seed,capture=n,road_xdomain=(PROTO=='dyno' and n in ROAD),detector='B5_lgbm_LOAO',heldout=ho,tau=tau,**eval_ambient(D[n],f(XT[n]),tau)))
            for n in ATK:
                if attack_type(n)==ho: rows.append(dict(fold=k,seed=seed,capture=n,type=ho,masq=bool(ATK_META[n]['modified']),detector='B5_lgbm_LOAO',heldout=ho,tau=tau,**eval_attack(D[n],ATK_META[n],f(XK[n]),tau)))
        print('LGB fold',k,ho,time.time()-T0,flush=True)
pd.DataFrame(rows).to_csv(f'{OUT}/raw_learned_attack_{PROTO}.csv',index=False); pd.DataFrame(amb).to_csv(f'{OUT}/raw_learned_ambient_{PROTO}.csv',index=False)
open(f'{OUT}/learned_meta_{PROTO}.txt','w').write(f'AE params {nparams}\n'); print('done',time.time()-T0)
