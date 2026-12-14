import json,glob,os,numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import roc_curve
E='/workspace/q1_experiments/E2'; T=E+'/e2_summary_tables/'; F='/workspace/q1_papers/E2/figs'; os.makedirs(F,exist_ok=True)
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.titlesize':8,'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42})
NAMES={'B1_timing':'B1 Timing','B2_id_transition':'B2 ID transition','B3_bitflip_nll':'B3 Bit-flip NLL','B4_bit_autoencoder':'B4 Autoencoder','B5_lgbm_LOAO':'B5 LightGBM (LOAO)','B1_timing+I':'B1 + integrator','B3_bitflip_nll+I':'B3 + integrator','PROP_noIntegrator':'Budgeted, no integrator','PROPOSED':'Budgeted detector (BD)'}
TYP={'correlated_signal':'Correlated signal','fuzzing':'Fuzzing','max_engine_coolant_temp':'Max coolant temp.','max_speedometer':'Max speedometer','reverse_light_off':'Reverse light off','reverse_light_on':'Reverse light on'}
# Fig 2 heatmap
A=pd.read_csv(T+'T4_auroc_per_attack_type.csv'); cols=list(NAMES)
lab=[f"{TYP[t]} ({'M' if m else 'R'})" for t,m in zip(A.type,A.masq)]
fig,ax=plt.subplots(figsize=(7.0,3.1)); V=A[cols].values
im=ax.imshow(V,cmap='RdYlGn',vmin=0,vmax=1,aspect='auto')
for i in range(V.shape[0]):
    for j in range(V.shape[1]): ax.text(j,i,f'{V[i,j]:.2f}',ha='center',va='center',fontsize=6.3,color='k')
ax.set_xticks(range(len(cols))); ax.set_xticklabels([NAMES[c] for c in cols],rotation=25,ha='right'); ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab)
cb=fig.colorbar(im,ax=ax,fraction=0.025,pad=0.01); cb.set_label('Frame-level AUROC')
fig.tight_layout(); fig.savefig(F+'/fig_auroc_heatmap.pdf'); plt.close()
# Fig 3 ROC masquerade pooled fold0 + operating points
raw=pd.read_csv(E+'/raw_oneclass_attack_dyno.csv'); tau=raw[raw.fold==0].groupby('detector').tau.first()
sys_path=__import__('sys').path; sys_path.insert(0,E); from e2_common import load
fig,axs=plt.subplots(1,2,figsize=(7.0,2.6))
for ax,masq in zip(axs,[True,False]):
    caps=[os.path.basename(f)[11:-4] for f in sorted(glob.glob(E+'/scores/dyno_fold0_*.npz'))]
    caps=[c for c in caps if (c.endswith('masquerade')==masq) and not c.startswith('accelerator')]
    for det,c in [('B1_timing','tab:blue'),('B2_id_transition','tab:orange'),('B3_bitflip_nll','tab:purple'),('PROPOSED','tab:green')]:
        ys=[];ss=[]
        for cap in caps:
            z=np.load(E+f'/scores/dyno_fold0_{cap}.npz'); d=load(cap,'attacks'); ys.append(d['y']); ss.append(z[det])
        y=np.concatenate(ys); s=np.concatenate(ss); fpr,tpr,_=roc_curve(y,s)
        ax.plot(fpr,tpr,color=c,lw=1.1,label=NAMES[det]); op=(s>tau[det]); ax.plot((op&(y==0)).sum()/(y==0).sum(),(op&(y==1)).sum()/(y==1).sum(),'o',color=c,ms=4,mec='k',mew=0.5)
    ax.plot([0,1],[0,1],'k:',lw=0.6); ax.set_xscale('symlog',linthresh=1e-3); ax.set_xlim(0,1); ax.set_ylim(0,1.01)
    ax.set_xlabel('False-positive rate (frames, symlog)'); ax.set_ylabel('True-positive rate (frames)'); ax.set_title('Masquerade captures (fold 0)' if masq else 'Raw (message-conflict) captures (fold 0)'); ax.grid(alpha=0.3,lw=0.4)
axs[0].legend(loc='lower right',frameon=False)
fig.tight_layout(); fig.savefig(F+'/fig_roc_operating.pdf'); plt.close()
# Fig 4 operating point: event detection vs FA/h + latency
M=pd.read_csv(T+'T3_main_results.csv').set_index('detector').loc[cols]
ra=pd.concat([raw,pd.read_csv(E+'/raw_learned_attack_dyno.csv')]); ra=ra[~ra.type.str.startswith('accelerator')]
fig,axs=plt.subplots(1,2,figsize=(7.0,2.6))
ax=axs[0]; x=np.arange(len(cols)); w=0.38
ax.bar(x-w/2,100*M.event_det_rate,w,label='All attacks',color='#4c72b0'); ax.bar(x+w/2,100*M.event_det_masq,w,label='Masquerade',color='#dd8452')
ax.set_xticks(x); ax.set_xticklabels([NAMES[c] for c in cols],rotation=35,ha='right',fontsize=6.3); ax.set_ylabel('Event detection rate (%)'); ax.legend(frameon=False,loc='upper left')
ax2=ax.twinx(); ax2.plot(x,M.FA_per_h_dyno,'k^',ms=4,label='False alarms/h (dyno)'); ax2.set_ylabel('False alarms/h (dyno)'); ax2.legend(frameon=False,loc='upper center',bbox_to_anchor=(0.62,1.0))
ax=axs[1]; data=[np.clip(ra[(ra.detector==c)&ra.latency_ms.notna()].latency_ms.values,0.1,None) for c in cols]; keep=[i for i,dd in enumerate(data) if len(dd)>0]
ax.boxplot([data[i] for i in keep],positions=range(len(keep)),widths=0.6,flierprops=dict(ms=2)); ax.set_yscale('log')
ax.set_xticks(range(len(keep))); ax.set_xticklabels([NAMES[cols[i]]+f' (n={len(data[i])})' for i in keep],rotation=35,ha='right',fontsize=6.3); ax.set_ylabel('Detection latency (ms, log)'); ax.grid(alpha=0.3,lw=0.4,axis='y')
fig.tight_layout(); fig.savefig(F+'/fig_operating_latency.pdf'); plt.close()
# Fig 5 time per frame
B=pd.read_csv(T+'T11_mcu_budget.csv')
rows=[('BD (this work), F4 est.',B.loc[B.model=='PROPOSED','cycles_est'].item()/168e6*1e6,'#2a9d8f'),('B1 timing, F4 est.',B.loc[B.model=='B1_timing','cycles_est'].item()/168e6*1e6,'#8ab17d'),('B3 bit-flip, F4 est.',B.loc[B.model=='B3_bitflip_nll','cycles_est'].item()/168e6*1e6,'#8ab17d'),('B5 LightGBM 32x4, F4 est.',B.loc[B.model=='B5_lgbm_32x4','cycles_est'].item()/168e6*1e6,'#8ab17d'),('B4 autoencoder FP32, F4 est.',B.loc[B.model=='B4_bit_autoencoder','cycles_est'].item()/168e6*1e6,'#e9c46a'),
 ('FPGA DPU IDS-ECU [rep.]',240,'#bbbbbb'),('HW-NAS, Raspberry Pi [rep.]',2800,'#bbbbbb'),('TinyCAN-IDS [rep.]',7950,'#bbbbbb')]
fig,ax=plt.subplots(figsize=(7.0,2.4)); y=np.arange(len(rows))
ax.barh(y,[r[1] for r in rows],color=[r[2] for r in rows]); ax.set_xscale('log'); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis()
for v,lbl,ls in [(222,'Back-to-back 8-byte frame at 500 kbit/s (222 µs)','--'),(1e6/2582,'Mean gap at peak load, 2582 frames/s (387 µs)',':')]: ax.axvline(v,color='r',ls=ls,lw=1,label=lbl)
ax.legend(loc='upper right',frameon=True,fontsize=6.3)
for i,r in enumerate(rows): ax.text(r[1]*1.1,i,(f'{r[1]:.3g} µs' if r[1]<1000 else f'{r[1]/1000:.3g} ms'),va='center',fontsize=6.3)
ax.set_xlabel('Per-frame processing time (µs, log scale)'); ax.set_xlim(0.05,6e4); ax.grid(alpha=0.3,lw=0.4,axis='x')
fig.tight_layout(); fig.savefig(F+'/fig_mcu_budget.pdf'); plt.close()
# Fig 1 overview
fig,ax=plt.subplots(figsize=(7.2,3.2)); ax.axis('off'); ax.set_xlim(0,100); ax.set_ylim(0,30)
def box(x,y,w,h,t,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.4,rounding_size=1.2',fc=c,ec='k',lw=0.6)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=5.6,linespacing=1.25)
box(1,17,17,11,'ROAD raw CAN logs\n12 ambient (2.98 h)\n33 attack (28.4 min)\n28.2 M frames','#e8f1fa')
box(1,2,17,11,'Capture-disjoint folds\n10 dyno ambient: train/val/test\nattacks: test only\nroad ambient: cross-domain','#e8f1fa')
box(22,17,22,11,'Per-frame features, O(1)\nT: early arrival vs. per-ID mean\nV: unseen byte value (bitmap)\nD: byte-delta envelope','#eaf5e9')
box(22,2,22,11,'R: stuck-byte run length\nP: correlated byte-pair envelope\nInteger count v_k per frame\nper-ID integrator, alpha = 1/16','#eaf5e9')
box(48,9.5,17,11,'Threshold = max score\non validation ambient\n(zero validation\nfalse alarms)','#fff4e0')
box(70,17,29,11,'Measurement outputs\nAUROC by attack and stealth level\nevent detection, latency, FA/h\nleave-one-attack-type-out','#fde8e8')
box(70,2,29,11,'Line-rate budget (analytical)\n222 µs back-to-back frame\n≈356 cycles/frame (≈1% of F4)\n416 B code (Cortex-M4F)','#fde8e8')
for (x0,y0,x1,y1) in [(18,22.5,23,22.5),(18,7.5,23,7.5),(33,17,33,13),(43,15,48,15),(65,15,70,22.5),(65,15,70,7.5)]:
    ax.annotate('',xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle='->',lw=0.8))
fig.savefig(F+'/fig_overview.pdf',bbox_inches='tight'); fig.savefig(F+'/graphical_abstract.png',dpi=300,bbox_inches='tight'); plt.close()
inv=pd.read_csv(T+'T1_capture_inventory.csv'); a=inv[inv.kind=='attacks']
g=a.groupby(['type','masq']).agg(n=('capture','count'),dur=('dur_s','sum'),inj=('n_attack','sum'),tid=('inj_id','first'),rp=('target_rate_pre_hz','mean'),rw=('target_rate_win_hz','mean')).round(1); print(g.to_string())
print(tau.round(3).to_dict())
