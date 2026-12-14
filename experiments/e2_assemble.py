# Assembles e2_full_results.json from e2_full_results_core.json, e2_inventory.json and e2_mcu_budget.json (run after e2_analyze.py and e2_mcu.py)
import json
OUT='/workspace/q1_experiments/E2'
core=json.load(open(OUT+'/e2_full_results_core.json')); inv=json.load(open(OUT+'/e2_inventory.json')); mcu=json.load(open(OUT+'/e2_mcu_budget.json'))
full=dict(dataset=dict(name='ROAD CAN Intrusion Dataset',doi='10.5281/zenodo.10462796',url='https://zenodo.org/records/10462796',license='CC BY 4.0',zip_bytes=556718276,md5='cab184cfc2fe12c0834bc46188c0f330',md5_verified=True,
 paper='Verma ME, Bridges RA, Iannacone MD, Hollifield SC, Moriano P, Hespeler SC, Kay B, Combs FL. A comprehensive guide to CAN IDS data and introduction of the ROAD dataset. PLOS ONE 19(1): e0296879, 2024. doi:10.1371/journal.pone.0296879',**inv),
 label_crosscheck='our labels vs official signal_extractions Label column: 17/17 overlapping captures agree within 0-2 frames (T0_label_crosscheck.csv)',
 protocol=dict(primary='dyno: 10 on-dyno ambient captures in 4 capture-disjoint folds (test=F_k, val=F_k+1, train=rest); all 33 attack captures are on-dyno and test-only; the 2 on-road ambient captures scored as cross-domain FA test. Threshold = max score on validation ambient (zero validation false alarms). Fixed a priori: alpha=1/16, unit weights.',
   disclosed_deviation='A first run with all 12 ambient captures (incl. on-road) in the folds was executed first (raw_*_all.csv, one-class detectors only); the switch to the dyno protocol was decided after seeing that run (on-road ambient produced ~1200 alarm episodes/h). Both are saved.',
   accelerator='accelerator captures have no injected frames (readme); excluded from frame metrics, alarm fraction reported in T10.'),
 results=core,mcu=mcu)
json.dump(full,open(OUT+'/e2_full_results.json','w'),indent=1,default=float)
