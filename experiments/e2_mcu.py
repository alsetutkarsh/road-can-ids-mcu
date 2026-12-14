import json,pickle,numpy as np,pandas as pd
OUT='/workspace/q1_experiments/E2'
inv=pd.read_csv(OUT+'/e2_summary_tables/T1_capture_inventory.csv')
M=pickle.load(open(OUT+'/oneclass_models_dyno.pkl','rb'))
nid=max(int(m['known'].sum()) for m in M.values()); maxp=max(int(m['pairsel'].sum(1).max()) for m in M.values()); totp=max(int(m['pairsel'].sum()) for m in M.values())
R=500e3; Tmin=111/R; Tstuff=135/R   # 8-byte CAN 2.0A frame incl. 3-bit IFS, no stuffing / worst-case stuffing (approx.)
amb=inv[inv.kind=='ambient']; peak_fps=int(inv.peak_fps_1s.max()); peak_amb=int(amb.peak_fps_1s.max()); mean_fps=float(amb.frames.sum()/amb.dur_s.sum())
load_peak=peak_fps*125/R
# op counts (integer ops, incl. loads/compares), analytical
ops=dict(PROPOSED=8*12+6+4*maxp+6+10, B1_timing=10, B2_id_transition=8, B3_bitflip_nll=64*3+10, B5_lgbm_32x4=32*4*3+60+40)
ae_mac=137*32+32*8+16*32+32*128; ae_params=ae_mac+32+8+32+128+(nid+1)*8
rows=[]
def mem(name):
    if name=='PROPOSED': return dict(flash=4096+nid*8*32+nid*(4+8+16+1+4*maxp)+416, ram=(nid+1)*32)
    if name=='B1_timing': return dict(flash=4096+nid*4, ram=(nid+1)*4)
    if name=='B2_id_transition': return dict(flash=4096+(nid+1)**2*4, ram=2)
    if name=='B3_bitflip_nll': return dict(flash=4096+nid*64*2*4, ram=(nid+1)*8)
    if name=='B5_lgbm_32x4': return dict(flash=32*15*8+32*16*4, ram=(nid+1)*32)
cyc_per_op=2.0
for name,o in ops.items():
    m=mem(name); rows.append(dict(model=name,ops_per_frame=o,cycles_est=o*cyc_per_op,flash_B_fp32=m['flash'],flash_B_int8=None,ram_B=m['ram']))
rows.append(dict(model='B4_bit_autoencoder',ops_per_frame=ae_mac,cycles_est=ae_mac*3.0,flash_B_fp32=ae_params*4,flash_B_int8=ae_params,ram_B=(137+32+8+16+32+128+128)*4,cycles_est_int8=ae_mac*0.75))
rows.append(dict(model='TinyCAN-IDS (reported, not re-run)',ops_per_frame=None,cycles_est=None,reported_latency_ms=7.95))
df=pd.DataFrame(rows)
for mcu,f in [('STM32F4_168MHz_192kB',168e6),('STM32H7_480MHz_1MB',480e6)]:
    B=f*Tmin; df[f'{mcu}_cycle_budget_backtoback']=B
    df[f'{mcu}_util_backtoback_%']=100*df.cycles_est/B
    df[f'{mcu}_util_at_peak_fps_%']=100*df.cycles_est*peak_fps/f
    df[f'{mcu}_fits_backtoback']=df.cycles_est<=B
df['STM32F4_ram_fits']=df.ram_B<192*1024
df.to_csv(OUT+'/e2_summary_tables/T11_mcu_budget.csv',index=False)
info=dict(bus_rate_assumed_bps=R,bus_rate_note='ROAD does not state the bit rate; 500 kbit/s assumed per brief',T_frame_min_us=Tmin*1e6,T_frame_stuffed_us=Tstuff*1e6,
  peak_frames_per_s_any=peak_fps,peak_frames_per_s_ambient=peak_amb,mean_frames_per_s_ambient=mean_fps,approx_bus_load_peak=load_peak,
  n_known_ids=nid,max_pairs_per_id=maxp,total_selected_pairs=totp,ae_mac=ae_mac,ae_params=ae_params,cycles_per_int_op_assumed=cyc_per_op,
  ae_cycles_per_mac_fp32_assumed=3.0,ae_cycles_per_mac_int8_assumed=0.75,
  compiled_kernel='arm-none-eabi-gcc 14.2.1 -O2: ids_update .text 416 B (Cortex-M4F) / 420 B (Cortex-M7); placeholder tables .rodata 39,712 B with MAXP=8, .bss 3,424 B',
  timing_caveat='cycle counts are analytical estimates; nothing was timed on a board')
json.dump(info,open(OUT+'/e2_mcu_budget.json','w'),indent=1,default=float)
pd.set_option('display.width',250); print(df.round(2).to_string()); print(json.dumps(info,indent=1,default=float))
