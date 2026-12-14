import sys,json,numpy as np,pandas as pd
from multiprocessing import Pool
sys.path.insert(0,'/workspace/q1_experiments/E2'); from e2_common import *
def job(a):
    n,k=a; d=load(n,k); t=d['t']; ids=d['id']
    dt=np.diff(t); 
    r=dict(capture=n,kind=k,frames=len(t),dur_s=float(t[-1]-t[0]),uniq_ids=int(len(np.unique(ids))),
      mean_fps=len(t)/max(t[-1]-t[0],1e-9),min_dt_us=float(dt[dt>=0].min()*1e6),p01_dt_us=float(np.percentile(dt,1)*1e6),
      peak_fps_1s=int(np.bincount(((t-t[0])).astype(int)).max()), dlc_lt8=int((d['dlc']<8).sum()),n_attack=int(d['y'].sum()),
      t0=float(t[0]))
    if k=='attacks':
        m=ATK_META[n]; r.update(type=attack_type(n),masq=bool(m['modified']),inj_id=m['injection_id'],interval=m['injection_interval'])
        if m['injection_interval']:
            s,e=m['injection_interval']; el=t-t[0]; inw=(el>=s)&(el<=e)
            if m['injection_id']!='XXX':
                iid=int(m['injection_id'],16); r['target_frames_in_window']=int((inw&(ids==iid)).sum())
                pre=(el<s)&(ids==iid); r['target_rate_pre_hz']=float(pre.sum()/max(s,1e-9)); r['target_rate_win_hz']=float(r['target_frames_in_window']/max(e-s,1e-9))
            else: r['fuzz_ids_injected']=int(len(np.unique(ids[d['y']==1])))
    return r
if __name__=='__main__':
    jobs=[(n,'ambient') for n in AMB]+[(n,'attacks') for n in ATK]
    with Pool(6) as p: rows=p.map(job,jobs)
    df=pd.DataFrame(rows); os.makedirs(OUT+'/e2_summary_tables',exist_ok=True)
    df.to_csv(OUT+'/e2_summary_tables/T1_capture_inventory.csv',index=False)
    # cross-check labels vs official signal-extraction CSV labels
    chk=[]
    for n in ATK:
        f=f'{ROOT}/signal_extractions/attacks/{n}.csv'
        if os.path.exists(f):
            c=pd.read_csv(f,usecols=['Label','Time','ID']); d=load(n,'attacks')
            chk.append(dict(capture=n,csv_rows=len(c),log_frames=len(d['t']),csv_attack=int(c.Label.sum()),our_attack=int(d['y'].sum()),
              csv_first_attack_t=float(c.Time[c.Label==1].min()) if c.Label.sum() else None,csv_t_last=float(c.Time.max())))
    pd.DataFrame(chk).to_csv(OUT+'/e2_summary_tables/T0_label_crosscheck.csv',index=False)
    allids=set()
    for n in AMB: allids|=set(np.unique(load(n,'ambient')['id']).tolist())
    json.dump(dict(log_format='(timestamp_s) can0 IIIHEX#PAYLOADHEX',n_ambient=len(AMB),n_attack=len(ATK),
      ambient_hours=float(df[df.kind=='ambient'].dur_s.sum()/3600),attack_minutes=float(df[df.kind=='attacks'].dur_s.sum()/60),
      total_frames=int(df.frames.sum()),ambient_unique_ids=len(allids)),open(OUT+'/e2_inventory.json','w'),indent=1)
    pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
    print(df.drop(columns=['t0','kind']).round(2).to_string())
    print(pd.DataFrame(chk).to_string()); print(open(OUT+'/e2_inventory.json').read())
