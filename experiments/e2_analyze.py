import sys,json,numpy as np,pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0,'/workspace/q1_experiments/E2'); from e2_common import OUT
P='dyno'; T=OUT+'/e2_summary_tables/'
a=pd.concat([pd.read_csv(f'{OUT}/raw_oneclass_attack_{P}.csv').assign(seed=0),pd.read_csv(f'{OUT}/raw_learned_attack_{P}.csv')])
b=pd.concat([pd.read_csv(f'{OUT}/raw_oneclass_ambient_{P}.csv').assign(seed=0),pd.read_csv(f'{OUT}/raw_learned_ambient_{P}.csv')])
acc=a[a.type.str.startswith('accelerator')]; a=a[~a.type.str.startswith('accelerator')]
MAIN=['B1_timing','B2_id_transition','B3_bitflip_nll','B4_bit_autoencoder','B5_lgbm_LOAO','B1_timing+I','B3_bitflip_nll+I','PROP_noIntegrator','PROPOSED']
rng=np.random.default_rng(0)
def ci(x,B=10000):
    x=np.asarray(x); bs=x[rng.integers(0,len(x),(B,len(x)))].mean(1); return float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))
cap=a.groupby(['detector','capture','type','masq']).agg(auroc=('auroc','mean'),det=('detected','mean'),lat=('latency_ms','median'),latf=('latency_target_frames','median'),tp=('tp','mean'),fp=('fp','mean'),fn=('fn','mean'),pre=('pre_attack_alarm_episodes','mean')).reset_index()
amb=b[b.road_xdomain!=True]; road=b[b.road_xdomain==True]
def fa(df): 
    g=df.groupby(['detector','seed','heldout'],dropna=False).apply(lambda x: x.fa_episodes.sum()/x.hours.sum()); return g.groupby('detector').mean()
FA=fa(amb); FAR=fa(road)
res={'protocol':P,'detectors':{}}; rows=[]
prop=cap[cap.detector=='PROPOSED'].set_index('capture')
for d in sorted(cap.detector.unique(),key=lambda x:(x not in MAIN, MAIN.index(x) if x in MAIN else 0, x)):
    c=cap[cap.detector==d].set_index('capture'); r=dict(detector=d)
    for nm,sel in [('all',c.index),('masq',c.index[c.masq]),('nonmasq',c.index[~c.masq])]:
        x=c.loc[sel,'auroc'].values; r[f'AUROC_{nm}']=x.mean(); lo,hi=ci(x); r[f'AUROC_{nm}_CI']=f'[{lo:.3f},{hi:.3f}]'
        if d!='PROPOSED':
            pp=prop.loc[sel,'auroc'].values
            try: r[f'p_vs_PROP_{nm}']=wilcoxon(pp,x).pvalue
            except Exception: r[f'p_vs_PROP_{nm}']=np.nan
    r['event_det_rate']=c.det.mean(); r['event_det_masq']=c.det[c.masq].mean()
    r['median_latency_ms']=np.nanmedian(c.lat); r['median_latency_target_frames']=np.nanmedian(c.latf)
    tp,fp,fn=c.tp.sum(),c.fp.sum(),c.fn.sum(); r['frame_P']=tp/max(tp+fp,1); r['frame_R']=tp/max(tp+fn,1); r['frame_F1']=2*tp/max(2*tp+fp+fn,1)
    r['FA_per_h_dyno']=FA.get(d,np.nan); r['FA_per_h_road_xdomain']=FAR.get(d,np.nan)
    r['pre_attack_alarm_eps_per_capture']=c.pre.mean()
    rows.append(r)
M=pd.DataFrame(rows); M.to_csv(T+'T3_main_results.csv',index=False)
pt=cap.pivot_table(index=['type','masq'],columns='detector',values='auroc').reindex(columns=[m for m in MAIN]); pt.to_csv(T+'T4_auroc_per_attack_type.csv')
pdt=cap.pivot_table(index=['type','masq'],columns='detector',values='det').reindex(columns=MAIN); pdt.to_csv(T+'T5_event_detection_per_type.csv')
plat=cap.pivot_table(index=['type','masq'],columns='detector',values='lat').reindex(columns=MAIN); plat.to_csv(T+'T6_latency_ms_per_type.csv')
# seed variability (fold 0) for learned
sv=a[(a.fold==0)&a.detector.isin(['B4_bit_autoencoder','B5_lgbm_LOAO'])].groupby(['detector','seed']).auroc.mean().groupby('detector').agg(['mean','std']); sv.to_csv(T+'T7_seed_variability_fold0.csv')
loao=a[a.detector=='B5_lgbm_LOAO'].groupby(['heldout','masq']).auroc.mean().unstack(); loao.to_csv(T+'T8_lgbm_leave_one_attack_type_out.csv')
abl=M[M.detector.str.startswith(('ABL','PROP'))][['detector','AUROC_all','AUROC_masq','AUROC_nonmasq','event_det_rate','FA_per_h_dyno']]; abl.to_csv(T+'T9_ablation.csv',index=False)
accr=acc.groupby(['detector']).alarm_frac_seconds.mean(); accr.to_csv(T+'T10_accelerator_alarm_fraction.csv')
res['main']=M.to_dict('records'); res['auroc_per_type']=pt.reset_index().to_dict('records'); res['seed_var']=sv.reset_index().to_dict('records')
res['loao']=loao.reset_index().to_dict('records'); res['accelerator_alarm_fraction']=accr.to_dict()
json.dump(res,open(OUT+'/e2_full_results_core.json','w'),indent=1,default=float)
pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
print(M[M.detector.isin(MAIN)][['detector','AUROC_all','AUROC_all_CI','AUROC_masq','AUROC_masq_CI','AUROC_nonmasq','p_vs_PROP_all','p_vs_PROP_masq','event_det_rate','event_det_masq','median_latency_ms','median_latency_target_frames','frame_F1','FA_per_h_dyno','FA_per_h_road_xdomain']].round(4).to_string())
print(pt.round(3).to_string()); print(pdt.round(2).to_string()); print(sv.round(4)); print(loao.round(3)); print(abl.round(3).to_string()); print(accr.round(3))
