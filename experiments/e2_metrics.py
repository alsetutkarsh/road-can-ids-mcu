import numpy as np
from sklearn.metrics import roc_auc_score
FOLDS=[['ambient_highway_street_driving_long','ambient_dyno_drive_basic_short','ambient_dyno_drive_radio_infotainment'],
 ['ambient_dyno_exercise_all_bits','ambient_dyno_drive_benign_anomaly','ambient_dyno_drive_extended_short'],
 ['ambient_dyno_drive_basic_long','ambient_highway_street_driving_diagnostics','ambient_dyno_reverse'],
 ['ambient_dyno_idle_radio_infotainment','ambient_dyno_drive_extended_long','ambient_dyno_drive_winter']]
import os
PROTO=os.environ.get('E2_PROTOCOL','all')
ROAD=['ambient_highway_street_driving_long','ambient_highway_street_driving_diagnostics']
if PROTO=='dyno':
    FOLDS=[[c for c in f if c not in ROAD] for f in FOLDS]
def fold_split(k):
    return dict(test=FOLDS[k],val=FOLDS[(k+1)%4],train=FOLDS[(k+2)%4]+FOLDS[(k+3)%4])

def episodes(t_alarm,gap=1.0):
    if len(t_alarm)==0: return 0
    return int(1+np.sum(np.diff(np.sort(t_alarm))>gap))

def eval_attack(d,meta,score,tau):
    t=d['t']-d['t'][0]; y=d['y']; al=score>tau; r={}
    if y.min()!=y.max(): r['auroc']=float(roc_auc_score(y,score))
    tp=int((al&(y==1)).sum()); fp=int((al&(y==0)).sum()); fn=int(((~al)&(y==1)).sum())
    r.update(tp=tp,fp=fp,fn=fn)
    iv=meta['injection_interval']
    if iv is None:
        r['alarm_frac_seconds']=float(len(np.unique(t[al].astype(int)))/max(t[-1],1)); return r
    s,e=iv; win=(t>=s)&(t<=e)
    r['pre_attack_alarm_episodes']=episodes(t[al&(t<s)]); r['pre_attack_s']=float(s)
    hit=np.where(al&win)[0]
    r['detected']=int(len(hit)>0)
    if len(hit):
        r['latency_ms']=float((t[hit[0]]-s)*1000)
        if meta['injection_id'] not in (None,'XXX'):
            iid=int(meta['injection_id'],16); r['latency_target_frames']=int(((d['id']==iid)&(t>=s)&(t<=t[hit[0]])).sum())
        else: r['latency_target_frames']=int(((y==1)&(t>=s)&(t<=t[hit[0]])).sum())
    return r

def eval_ambient(d,score,tau):
    t=d['t']; al=score>tau
    return dict(fa_episodes=episodes(t[al]),hours=float((t[-1]-t[0])/3600),alarm_frames=int(al.sum()),frames=len(t))
