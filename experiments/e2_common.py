import json, os, re, numpy as np, pandas as pd
ROOT='/workspace/q1_data/E2/road'
CACHE='/workspace/q1_data/E2/parsed'
OUT='/workspace/q1_experiments/E2'
os.makedirs(CACHE,exist_ok=True)
AMB_META=json.load(open(f'{ROOT}/ambient/capture_metadata.json'))
ATK_META=json.load(open(f'{ROOT}/attacks/capture_metadata.json'))

def parse_log(path):
    df=pd.read_csv(path,sep=' ',header=None,names=['t','bus','f'],dtype=str,engine='c')
    t=df['t'].str.slice(1,-1).astype(np.float64).values
    sp=df['f'].str.split('#',n=1,expand=True)
    ids=sp[0].apply(lambda s:int(s,16)).values.astype(np.uint16)
    pay=sp[1].fillna('')
    dlc=(pay.str.len()//2).values.astype(np.uint8)
    padded=pay.str.ljust(16,'0').str.slice(0,16)
    b=np.frombuffer(bytes.fromhex(''.join(padded.tolist())),dtype=np.uint8).reshape(-1,8)
    return t,ids,dlc,b

def load(name,kind):
    fn=f'{CACHE}/{name}.npz'
    if os.path.exists(fn):
        z=np.load(fn); return {k:z[k] for k in z.files}
    t,ids,dlc,b=parse_log(f'{ROOT}/{kind}/{name}.log')
    o=np.argsort(t,kind='stable'); t,ids,dlc,b=t[o],ids[o],dlc[o],b[o]
    y=np.zeros(len(t),np.uint8)
    if kind=='attacks':
        y=make_labels(name,t,ids,b)
    np.savez(fn,t=t,id=ids,dlc=dlc,b=b,y=y)
    return dict(t=t,id=ids,dlc=dlc,b=b,y=y)

def attack_type(name):
    n=re.sub(r'_\d+$','',name.replace('_masquerade',''))
    n=re.sub(r'_attack(_\d+)?$','',n); n=re.sub(r'_\d+$','',n)
    return n

def make_labels(name,t,ids,b):
    m=ATK_META[name]; y=np.zeros(len(t),np.uint8)
    if m['injection_interval'] is None: return y  # accelerator: no injected frames (per readme)
    el=t-t[0]; s,e=m['injection_interval']; inw=(el>=s-1e-6)&(el<=e+1e-6)
    pat=m['injection_data_str']
    if m['injection_id']=='XXX':  # fuzzing
        match=np.all(b==0xFF,axis=1)
        y[inw&match]=1; return y
    iid=int(m['injection_id'],16); sel=inw&(ids==iid)
    if m['modified']:  # masquerade: conflicting legit frames removed -> all target-ID frames in window are injected
        y[sel]=1; return y
    match=np.ones(len(t),bool)
    for k in range(8):
        h=pat[2*k:2*k+2]
        if h!='XX': match&=(b[:,k]==int(h,16))
    y[sel&match]=1; return y

AMB=sorted(AMB_META); ATK=sorted(ATK_META)
