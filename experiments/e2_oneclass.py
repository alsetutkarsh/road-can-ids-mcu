# One-class detectors (trained on ambient-train captures only): B1 timing, B2 ID-transition, B3 bit-flip NLL, Proposed + ablations
import sys,json,time,numpy as np,pandas as pd
from scipy.signal import lfilter
sys.path.insert(0,'/workspace/q1_experiments/E2'); from e2_common import *; from e2_metrics import *
NID=4096; PAIRS=[(i,j) for i in range(8) for j in range(i+1,8)]; ALPHA=1/16

def prep(d):
    ids=d['id'].astype(np.int64); n=len(ids); o=np.lexsort((np.arange(n),ids)); si=ids[o]
    first=np.ones(n,bool); first[1:]=si[1:]!=si[:-1]
    t=d['t'][o]; b=d['b'][o].astype(np.int16)
    dt=np.r_[np.nan,np.diff(t)]; dt[first]=np.nan
    db=np.zeros_like(b); db[1:]=np.abs(b[1:]-b[:-1]); db[first]=0
    xr=np.zeros((n,8),np.uint8); xr[1:]=(d['b'][o][1:]^d['b'][o][:-1]); xr[first]=0
    run=np.zeros((n,8),np.int32); ar=np.arange(n)
    for k in range(8):
        ch=first.copy(); ch[1:]|=b[1:,k]!=b[:-1,k]
        lc=np.maximum.accumulate(np.where(ch,ar,0)); run[:,k]=ar-lc
    return dict(o=o,id=si,first=first,t=t,b=b,dt=dt,db=db,xr=xr,run=run)

def stats(p):
    S={}; ids=p['id']; nf=~p['first']
    S['cnt']=np.bincount(ids,minlength=NID)
    S['sdt']=np.bincount(ids[nf],weights=p['dt'][nf],minlength=NID); S['ndt']=np.bincount(ids[nf],minlength=NID)
    seen=np.zeros((NID,8,256),bool)
    for k in range(8): seen[ids,k,p['b'][:,k]]=True
    S['seen']=seen
    md=np.zeros((NID,8),np.int32); mr=np.zeros((NID,8),np.int32); ch=np.zeros((NID,8),bool)
    for k in range(8):
        np.maximum.at(md[:,k],ids,p['db'][:,k]); np.maximum.at(mr[:,k],ids,p['run'][:,k]); np.logical_or.at(ch[:,k],ids,p['db'][:,k]>0)
    S['maxd']=md; S['maxrun']=mr; S['changes']=ch
    fl=np.zeros((NID,64)); xr=p['xr']
    for j in range(64): fl[:,j]=np.bincount(ids[nf],weights=((xr[nf,j//8]>>(7-j%8))&1).astype(np.float64),minlength=NID)
    S['flips']=fl
    o=p['o']; tid=np.empty_like(ids); tid[o]=ids  # time-ordered ids
    key=tid[:-1]*NID+tid[1:]; u,c=np.unique(key,return_counts=True); S['trans']=dict(zip(u.tolist(),c.tolist()))
    P=np.zeros((NID,len(PAIRS),6)); dmin=np.full((NID,len(PAIRS)),1e9); dmax=np.full((NID,len(PAIRS)),-1e9)
    bf=p['b'].astype(np.float64)
    for q,(i,j) in enumerate(PAIRS):
        x,y=bf[:,i],bf[:,j]
        for m,v in enumerate([np.ones_like(x),x,y,x*x,y*y,x*y]): P[:,q,m]=np.bincount(ids,weights=v,minlength=NID)
        dd=x-y; np.minimum.at(dmin[:,q],ids,dd); np.maximum.at(dmax[:,q],ids,dd)
    S['P']=P; S['dmin']=dmin; S['dmax']=dmax
    return S

def merge(Ss):
    M={}
    for k in ['cnt','sdt','ndt','flips','P']: M[k]=sum(S[k] for S in Ss)
    M['seen']=np.logical_or.reduce([S['seen'] for S in Ss]); M['changes']=np.logical_or.reduce([S['changes'] for S in Ss])
    for k in ['maxd','maxrun','dmax']: M[k]=np.maximum.reduce([S[k] for S in Ss])
    M['dmin']=np.minimum.reduce([S['dmin'] for S in Ss])
    tr={}
    for S in Ss:
        for a,c in S['trans'].items(): tr[a]=tr.get(a,0)+c
    M['trans']=tr; return M

def fit(M):
    m={}; m['known']=M['cnt']>0
    m['mu']=np.where(M['ndt']>0,M['sdt']/np.maximum(M['ndt'],1),np.nan)
    m['seen']=M['seen']; m['maxd']=M['maxd']; m['maxrun']=np.where(M['changes'],M['maxrun'],1<<30); 
    pf=np.clip(M['flips']/np.maximum(M['ndt'],1)[:,None],1e-4,1-1e-4); m['pf']=pf
    m['H']=-(pf*np.log(pf)+(1-pf)*np.log(1-pf)).sum(1)
    n,sx,sy,sxx,syy,sxy=[M['P'][:,:,i] for i in range(6)]; nn=np.maximum(n,1)
    vx=sxx/nn-(sx/nn)**2; vy=syy/nn-(sy/nn)**2; cov=sxy/nn-sx*sy/nn**2
    rho=np.where((vx>0.25)&(vy>0.25),cov/np.sqrt(np.maximum(vx*vy,1e-12)),0)
    m['pairsel']=(rho>0.98)&(n>1000); m['dmin']=M['dmin']; m['dmax']=M['dmax']
    cnt_prev={}
    for a,c in M['trans'].items(): cnt_prev[a//NID]=cnt_prev.get(a//NID,0)+c
    m['trans']=M['trans']; m['cprev']=cnt_prev; m['n_pairs']=int(m['pairsel'].sum()); return m

def integrate(v,ids):
    out=np.zeros(len(v)); # ids sorted -> contiguous groups
    bnd=np.r_[0,np.where(ids[1:]!=ids[:-1])[0]+1,len(ids)]
    for a,b in zip(bnd[:-1],bnd[1:]): out[a:b]=lfilter([ALPHA],[1,-(1-ALPHA)],v[a:b])
    return out

def score_all(p,m):
    ids=p['id']; kn=m['known'][ids]; n=len(ids); nf=~p['first']; sc={}
    mu=m['mu'][ids]; ratio=np.where(nf&kn,mu/np.maximum(p['dt'],1e-7),1.0)
    b1=np.log(np.maximum(ratio,1e-9)); b1[~kn]=10; sc['B1_timing']=b1
    L1=-np.log(m['pf']); L0=-np.log(1-m['pf']); nll=np.zeros(n)
    for a in range(0,n,500000):
        bits=np.unpackbits(p['xr'][a:a+500000],axis=1).astype(np.float32); ii=ids[a:a+500000]
        nll[a:a+500000]=(bits*L1[ii]+(1-bits)*L0[ii]).sum(1)
    nll=nll-m['H'][ids]; nll[~nf]=0; nll[~kn]=50; sc['B3_bitflip_nll']=nll
    # components
    tfl=(nf&kn&(p['dt']<0.5*mu)).astype(np.int32)
    nov=np.zeros(n,np.int32); dex=np.zeros(n,np.int32); rex=np.zeros(n,np.int32)
    for k in range(8):
        nov+=~m['seen'][ids,k,p['b'][:,k]]
        dex+=(p['db'][:,k]>m['maxd'][ids,k])&nf
        rex+=(p['run'][:,k]>m['maxrun'][ids,k])
    pv=np.zeros(n,np.int32); bf=p['b'].astype(np.int32)
    for q,(i,j) in enumerate(PAIRS):
        sel=m['pairsel'][ids,q]
        if sel.any():
            dd=bf[:,i]-bf[:,j]; pv+=sel&((dd<m['dmin'][ids,q])|(dd>m['dmax'][ids,q]))
    comp=dict(T=tfl,V=nov,D=dex,R=rex,P=pv)
    for c in comp: comp[c]=np.where(kn,comp[c],0)
    unk=np.where(kn,0,8)
    def comb(keys,integ=True):
        v=sum(comp[c] for c in keys)+unk; v=v.astype(np.float64)
        return integrate(v,ids) if integ else v
    sc['B1_timing+I']=integrate(np.where(kn,np.clip(b1,0,None),10.0),ids)
    sc['B3_bitflip_nll+I']=integrate(np.where(kn,np.clip(nll,0,None),50.0),ids)
    sc['PROPOSED']=comb('TVDRP'); sc['PROP_noIntegrator']=comb('TVDRP',False)
    for c in 'TVDRP': sc['ABL_only_'+c]=comb(c); sc['ABL_minus_'+c]=comb([x for x in 'TVDRP' if x!=c])
    # back to time order
    o=p['o']; out={}
    for k,v in sc.items(): w=np.empty(n); w[o]=v; out[k]=w
    # B2 transition (time order)
    tid=np.empty_like(ids); tid[o]=ids
    key=(tid[:-1]*NID+tid[1:]).tolist(); tr=m['trans']; cp=m['cprev']
    s2=np.zeros(n); s2[1:]=[-np.log(tr.get(a,0)/cp[a//NID] if tr.get(a,0)>0 else 1e-7) for a in key]
    out['B2_id_transition']=s2
    out['_comp_T']=np.empty(n); out['_comp_T'][o]=tfl
    return out

if __name__=='__main__':
    T0=time.time(); stat_cache={}
    for n in AMB: stat_cache[n]=stats(prep(load(n,'ambient')))
    print('stats',time.time()-T0,flush=True)
    rows=[]; amb_rows=[]; models={}
    preps_atk={n:(load(n,'attacks'),prep(load(n,'attacks'))) for n in ATK}
    for k in range(4):
        sp=fold_split(k); m=fit(merge([stat_cache[n] for n in sp['train']])); models[k]=m
        taus={}
        for n in sp['val']:
            s=score_all(prep(load(n,'ambient')),m)
            for det,v in s.items():
                if det.startswith('_'): continue
                taus[det]=max(taus.get(det,-np.inf),float(np.max(v)))
        for n in sp['test']+([r for r in ROAD] if PROTO=='dyno' else []):
            d=load(n,'ambient'); s=score_all(prep(d),m)
            for det,v in s.items():
                if det.startswith('_'): continue
                amb_rows.append(dict(fold=k,capture=n,road_xdomain=(PROTO=='dyno' and n in ROAD),detector=det,tau=taus[det],**eval_ambient(d,v,taus[det])))
        for n in ATK:
            d,p=preps_atk[n]; s=score_all(p,m)
            if k==0:
                np.savez_compressed(f'{OUT}/scores/{PROTO}_fold0_{n}.npz',**{a:s[a].astype(np.float32) for a in ['PROPOSED','B1_timing','B3_bitflip_nll','B2_id_transition']})
            for det,v in s.items():
                if det.startswith('_'): continue
                rows.append(dict(fold=k,capture=n,type=attack_type(n),masq=bool(ATK_META[n]['modified']),detector=det,tau=taus[det],**eval_attack(d,ATK_META[n],v,taus[det])))
        print('fold',k,'pairs',m['n_pairs'],time.time()-T0,flush=True)
    pd.DataFrame(rows).to_csv(f'{OUT}/raw_oneclass_attack_{PROTO}.csv',index=False)
    pd.DataFrame(amb_rows).to_csv(f'{OUT}/raw_oneclass_ambient_{PROTO}.csv',index=False)
    import pickle; pickle.dump({k:{kk:vv for kk,vv in m.items() if kk in ('mu','maxd','maxrun','pairsel','dmin','dmax','known','seen','n_pairs')} for k,m in models.items()},open(f'{OUT}/oneclass_models_{PROTO}.pkl','wb'))
    print('done',time.time()-T0)
