# E2 Phase 1: ROAD CAN IDS under an MCU budget (verified results, no manuscript)

## Dataset
- ROAD CAN Intrusion Dataset, Zenodo doi:10.5281/zenodo.10462796, CC BY 4.0. road.zip is 556,718,276 B; md5 cab184cfc2fe12c0834bc46188c0f330 (verified).
- Paper (Crossref): Verma ME, Bridges RA, Iannacone MD, Hollifield SC, Moriano P, Hespeler SC, Kay B, Combs FL. "A comprehensive guide to CAN IDS data and introduction of the ROAD dataset." PLOS ONE 19(1): e0296879, 2024. doi:10.1371/journal.pone.0296879.
- Contents: 12 ambient captures (2.98 h; 10 on the dyno, 2 on the road) and 33 attack captures (28.4 min, all on the dyno). Total 28,244,539 frames; 106 IDs in the ambient data; all ambient payloads are 8 bytes.
- Mean ambient rate: 2,251 frames/s. Peak 1-s count: 2,412 frames/s (ambient) and 2,582 frames/s (fuzzing). The bus bit rate is not stated in ROAD; 500 kbit/s is assumed.
- Masquerade (per the official readme): "_masquerade" logs are copies of the raw logs with the conflicting legitimate frames removed. The target ID keeps its rate (about 100 Hz, vs about 200 Hz in the raw logs). The 4 accelerator captures have no injected frames, so they are excluded from frame metrics.
- Our frame labels agree with the official signal_extractions Label column for 17/17 captures, to within 0–2 frames.

## Protocol
- Primary protocol: the 10 dyno ambient captures are split into 4 capture-disjoint folds (test, validation, train). Attack captures are used only for testing. Thresholds are set as the maximum score on validation ambient captures. The 2 on-road captures are scored as a cross-domain false-alarm test.
- Disclosed deviation: we first ran all 12 ambient captures in the folds (raw_*_all.csv). The switch to the dyno-only protocol was made after seeing that run. That decision is based on the metadata (all attacks are on the dyno), but it was taken after seeing results.

## Main results (29 labelled attack captures; per-capture AUROC; mean over folds/seeds; bootstrap 95% CI; Wilcoxon paired over captures vs PROPOSED)
See e2_summary_tables/T3_main_results.csv. PROPOSED reaches AUROC 0.945 [0.925, 0.962] overall and 0.928 [0.893, 0.962] on masquerade, the best among the baselines (p ≤ 0.027).

Weaknesses:
1. At the operating point (zero false alarms on validation), event detection is 17% (19% on masquerade), and fuzzing detection is 0%. Unknown-ID frames contribute a capped score of 8, below the threshold (≈6–11).
2. The masquerade gain comes mainly from the integrated timing flag. Timing-only with the integrator reaches 0.915 on masquerade, not significantly below PROPOSED (p = 0.31). Payload families without timing reach 0.778.
3. On the 1.18 h of road ambient, PROPOSED raises 641 false alarms/h.

These results are not strong enough for an IEEE Transactions positive-contribution claim.

## MCU (analytical; nothing was timed on a board)
See T11_mcu_budget.csv and e2_mcu_budget.json. With arm-none-eabi-gcc 14.2.1 at -O2, the ids_update kernel compiles to 416 B of .text on Cortex-M4F and 420 B on Cortex-M7.
