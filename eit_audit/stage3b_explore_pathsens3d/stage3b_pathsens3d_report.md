# Stage 3B-Explore-PathSens3D — Exact 3D FVM Sensitivity of Literature Pathology Brackets

**Date:** `2026-12-26` | **Branch:** `feat/step3b-1` (read-only exploration; zero repo/Git writes) | **Seed:** `42`
**Model:** 6-compartment 3D FVM-CEM (`complex128`, `ssor_cocg_fast`, `w=1.55`, `4.0 mm`, `60,222` active vox, Zenodo `3888381`, Setting `D1`, `yang_z`)
**Finalists:** `G2a opp_unique_d8` (`z=44/68 mm`, `DR=17.11 dB`) & `G2b opp_unique_d8` (`z=36/76 mm`, `DR=31.91 dB`), ± real-stacked `P⊥` (`J_pos_plus_zprop`, `r=48`)
**Backing Artifacts:** [`results/pathsens3d_full.csv`](results/pathsens3d_full.csv) | [`results/pathsens3d_dipole_vs_3dfvm.csv`](results/pathsens3d_dipole_vs_3dfvm.csv) | [`results/stage3b_pathsens3d_metrics.json`](results/stage3b_pathsens3d_metrics.json) | [`logs/step0_cases.txt`](logs/step0_cases.txt)

> [!IMPORTANT]
> **Caveat Labels (Preserved Verbatim):** Single 49 y male MRI (`3888381`), `+Y/-Y` chirality `UNVERIFIED`, `APPROX_DIGITIZED` (rabbit `ex vivo`), `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`, `MODELING_PROXY_ONLY`, `NEEDS_MANUAL_CITATION_CHECK`, `PARAMETRIC_PLACEHOLDER`, `APPROX_DIGITIZED_CYTOTOXIC_ISCHEMIC_RABBIT_GM_CONTROL`, `D1`-matched `P⊥` optimism, and **`K=16/64/256` ideal white-noise lower bounds** (omit `1/f` drift, motion, and cardiac/respiratory correlation).

## 1. Parity Gate & Timing Summary

- **Mesh & Solver:** `realistic_tet_mesh_6c.msh` (`odc-by`, MD5 `247d5f512295fb4fd8fe66031ba059fc`), `n_total_linear_solves=140` (`4` healthy + `136` warm-started lesion solves), `max_rel_res=1.00e-10`, `fallback_tol_count=0`, `max_recip_err=1.87e-11`, `max_gauge_err=3.47e-09`.
- **Wall time:** total **`1720.6 s`** (voxelization `30.9 s`, cold healthy `100 kHz` probe `17.44 s`, warm `30 mm` lesion probe `11.74 s`, sweep `1589.9 s`, RSS `544 MiB`).
- **Parity Gate vs `comp3d`:** **`ALL_PASS`** (`max_rel_diff = 0.00001%`, gate `<= 0.5%`).

| Parity Anchor (`opp_unique_d8`) | Got | `comp3d` Ref | Rel Diff (%) | Status |
|---|---:|---:|---:|---|
| `G2a 30center hem_clot_cur_5000 fdC_sub_pct` | `0.044429` | `0.044429` | `0.00000%` | `PASS` |
| `G2a 30center hem_clot_cur_5000 snr0_dB` | `67.046728` | `67.046728` | `0.00000%` | `PASS` |
| `G2a 30center hem_clot_cur_5000 phase_deg` | `-43.289530` | `-43.289530` | `0.00000%` | `PASS` |
| `G2a 30center gbm_cur_disp_p25_er15 fdC_sub_pct` | `0.017984` | `0.017984` | `0.00000%` | `PASS` |
| `G2a 30center gbm_cur_disp_p25_er15 snr0_dB` | `74.902401` | `74.902400` | `0.00000%` | `PASS` |
| `G2a 30center edema_cur_140hz_anchor fdC_sub_pct` | `0.018930` | `0.018930` | `0.00001%` | `PASS` |
| `G2a 30center edema_cur_140hz_anchor snr0_dB` | `74.457067` | `74.457066` | `0.00000%` | `PASS` |
| `G2a 20left_Y+ edema_cur_140hz_anchor ret_fdC_pct` | `50.679712` | `50.679718` | `0.00001%` | `PASS` |
| `G2b 30center hem_clot_cur_5000 fdC_sub_pct` | `0.059782` | `0.059782` | `0.00000%` | `PASS` |
| `G2b 30center hem_clot_cur_5000 snr0_dB` | `64.468613` | `64.468613` | `0.00000%` | `PASS` |
| `G2b 30center gbm_cur_disp_p25_er15 fdC_sub_pct` | `0.025489` | `0.025489` | `0.00000%` | `PASS` |
| `G2b 30center gbm_cur_disp_p25_er15 snr0_dB` | `71.873035` | `71.873035` | `0.00000%` | `PASS` |
| `G2b 30front edema_cur_140hz_anchor ret_fdC_pct` | `50.395545` | `50.395540` | `0.00001%` | `PASS` |
| `G2a adc_dr_100k_dB` | `17.106916` | `17.106916` | `0.00000%` | `PASS` |
| `G2b adc_dr_100k_dB` | `31.911819` | `31.911819` | `0.00000%` | `PASS` |

## 2.1 `G2a opp_unique_d8` (`DR = 17.11 dB`) — `30 mm center` Full Table

| `case_id` | `td@10k` (%) | `td@100k` (%) | `fdC_sub` (%) | `fdC_proj` (%) | `Ret%` | `phase` (°) | `SNR₀` (dB) | `SNR₀p` (dB) | `K=64*` (0/+10 dB) | `Δ dB` vs anc | `SAR` `tang0.25`/`ax0.5`/`D2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hem_clot_cur_5000` | `0.0452` | `0.0675` | `0.04443` | `0.03580` | `80.6` | `-43.29` | `67.05` | `68.92` | `50.86/60.86` | `+0.00` | `68.3/54.9/0.48` |
| `hem_clot_yang16_cd_abs` | `0.0478` | `0.0632` | `0.02993` | `0.02340` | `78.2` | `-29.54` | `70.48` | `72.61` | `54.55/64.55` | `-3.43` | `44.6/35.9/0.31` |
| `hem_clot_yang16_4ab_abs` | `0.0449` | `0.0603` | `0.03293` | `0.02624` | `79.7` | `-35.06` | `69.65` | `71.62` | `53.56/63.56` | `-2.60` | `50.0/40.3/0.35` |
| `hem_clot_yang16_cd_wmscaled` | `0.1164` | `0.1142` | `0.03332` | `0.02861` | `85.8` | `-19.17` | `69.55` | `70.87` | `52.81/62.81` | `-2.50` | `54.5/43.9/0.38` |
| `hem_fresh_gabriel` | `0.3499` | `0.3240` | `0.02773` | `0.01819` | `65.6` | `-3.62` | `71.14` | `74.81` | `56.74/66.74` | `-4.09` | `34.7/27.9/0.24` |
| `gbm_cur_disp_p25_er15` | `0.1901` | `0.2050` | `0.01798` | `0.01343` | `74.7` | `-4.43` | `74.90` | `77.44` | `59.38/69.38` | `+0.00` | `25.6/20.6/0.18` |
| `gbm_rasool_wm_matched_er15` | `0.1901` | `0.1936` | `0.00951` | `0.00777` | `81.6` | `-4.37` | `80.43` | `82.20` | `64.13/74.13` | `-5.53` | `14.8/11.9/0.10` |
| `gbm_rasool_wm_matched_er218` | `0.1904` | `0.1940` | `0.00895` | `0.00720` | `80.4` | `-4.03` | `80.97` | `82.86` | `64.80/74.80` | `-6.06` | `13.7/11.0/0.10` |
| `gbm_rasool_solid_flat_er15` | `0.2298` | `0.2019` | `0.02867` | `0.01935` | `67.5` | `-4.26` | `70.85` | `74.27` | `56.21/66.21` | `+4.05` | `36.9/29.7/0.26` |
| `gbm_rasool_solid_flat_er218` | `0.2299` | `0.2022` | `0.02805` | `0.01859` | `66.3` | `-3.55` | `71.04` | `74.61` | `56.55/66.55` | `+3.86` | `35.4/28.5/0.25` |
| `gbm_rasool_perinec_flat_er145` | `0.1628` | `0.1351` | `0.02783` | `0.01859` | `66.8` | `-3.87` | `71.11` | `74.62` | `56.55/66.55` | `+3.79` | `35.4/28.5/0.25` |
| `edema_cur_140hz_anchor` | `0.0211` | `0.0069` | `0.01893` | `0.01276` | `67.4` | `-64.92` | `74.46` | `77.88` | `59.82/69.82` | `+0.00` | `24.3/19.6/0.17` |
| `edema_moderate_030_flat` | `0.1902` | `0.1624` | `0.02894` | `0.01977` | `68.3` | `-5.22` | `70.77` | `74.08` | `56.02/66.02` | `+3.69` | `37.7/30.3/0.26` |
| `edema_plasma_proxy_071` | `0.3524` | `0.3260` | `0.02979` | `0.02085` | `70.0` | `-4.56` | `70.52` | `73.62` | `55.56/65.56` | `+3.94` | `39.8/32.0/0.28` |
| `ischemic_cytotoxic_yang16_cd` | `0.0337` | `0.0305` | `0.00373` | `0.00237` | `63.6` | `+0.06` | `88.57` | `92.50` | `74.44/84.44` | `-14.11` | `4.5/3.6/0.03` |

### `G2a opp_unique_d8` — `30 mm front` & `20 mm left_Y+` (edema/ischemic)

| `diam/loc` | `case_id` | `fdC_sub` (%) | `fdC_proj` (%) | `Ret%` | `phase` (°) | `SNR₀p` (dB) | `K=64*` (0/+10 dB) | `Δ dB` vs anc | `SAR` `tang0.25`/`ax0.5`/`D2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `30front` | `hem_clot_cur_5000` | `0.07131` | `0.04495` | `63.0` | `-63.28` | `66.95` | `48.88/58.88` | `+0.00` | `85.7/69.0/0.60` |
| `30front` | `hem_clot_yang16_cd_abs` | `0.04747` | `0.02754` | `58.0` | `-43.98` | `71.20` | `53.14/63.14` | `-3.53` | `52.5/42.3/0.37` |
| `30front` | `hem_clot_yang16_4ab_abs` | `0.05249` | `0.03199` | `60.9` | `-53.84` | `69.90` | `51.84/61.84` | `-2.66` | `61.0/49.1/0.43` |
| `30front` | `hem_clot_yang16_cd_wmscaled` | `0.04973` | `0.03824` | `76.9` | `-20.96` | `68.35` | `50.29/60.29` | `-3.13` | `72.9/58.7/0.51` |
| `30front` | `hem_fresh_gabriel` | `0.07318` | `0.04085` | `55.8` | `-3.22` | `67.78` | `49.72/59.72` | `+0.22` | `77.9/62.7/0.54` |
| `30front` | `gbm_cur_disp_p25_er15` | `0.02510` | `0.01512` | `60.2` | `-4.16` | `76.41` | `58.35/68.35` | `+0.00` | `28.8/23.2/0.20` |
| `30front` | `gbm_rasool_wm_matched_er15` | `0.01445` | `0.01088` | `75.3` | `-4.06` | `79.26` | `61.20/71.20` | `-4.80` | `20.8/16.7/0.15` |
| `30front` | `gbm_rasool_wm_matched_er218` | `0.01286` | `0.00954` | `74.2` | `-3.74` | `80.41` | `62.34/72.34` | `-5.81` | `18.2/14.6/0.13` |
| `30front` | `gbm_rasool_solid_flat_er15` | `0.06535` | `0.03828` | `58.6` | `-3.84` | `68.34` | `50.28/60.28` | `+8.31` | `73.0/58.8/0.51` |
| `30front` | `gbm_rasool_solid_flat_er218` | `0.06435` | `0.03661` | `56.9` | `-3.19` | `68.73` | `50.67/60.67` | `+8.18` | `69.8/56.2/0.49` |
| `30front` | `gbm_rasool_perinec_flat_er145` | `0.05869` | `0.03366` | `57.4` | `-3.48` | `69.46` | `51.39/61.39` | `+7.38` | `64.2/51.7/0.45` |
| `30front` | `edema_cur_140hz_anchor` | `0.03380` | `0.01922` | `56.9` | `-10.33` | `74.33` | `56.27/66.27` | `+0.00` | `36.6/29.5/0.26` |
| `30front` | `edema_moderate_030_flat` | `0.06258` | `0.03732` | `59.6` | `-4.67` | `68.56` | `50.50/60.50` | `+5.35` | `71.2/57.3/0.50` |
| `30front` | `edema_plasma_proxy_071` | `0.07684` | `0.04681` | `60.9` | `-4.18` | `66.59` | `48.53/58.53` | `+7.13` | `89.3/71.8/0.62` |
| `30front` | `ischemic_cytotoxic_yang16_cd` | `0.00772` | `0.00372` | `48.3` | `-1.54` | `88.58` | `70.52/80.52` | `-12.83` | `7.1/5.7/0.05` |
| `20left_Y+` | `edema_cur_140hz_anchor` | `0.01318` | `0.00668` | `50.7` | `-7.80` | `83.50` | `65.44/75.44` | `+0.00` | `12.7/10.3/0.09` |
| `20left_Y+` | `edema_moderate_030_flat` | `0.02135` | `0.01057` | `49.5` | `-5.61` | `79.52` | `61.46/71.46` | `+4.19` | `20.1/16.2/0.14` |
| `20left_Y+` | `edema_plasma_proxy_071` | `0.02171` | `0.01107` | `51.0` | `-5.02` | `79.11` | `61.05/71.05` | `+4.34` | `21.1/17.0/0.15` |
| `20left_Y+` | `ischemic_cytotoxic_yang16_cd` | `0.00358` | `0.00154` | `42.9` | `-3.32` | `96.26` | `78.20/88.20` | `-11.32` | `2.9/2.4/0.02` |

## 2.2 `G2b opp_unique_d8` (`DR = 31.91 dB`) — `30 mm center` Full Table

| `case_id` | `td@10k` (%) | `td@100k` (%) | `fdC_sub` (%) | `fdC_proj` (%) | `Ret%` | `phase` (°) | `SNR₀` (dB) | `SNR₀p` (dB) | `K=64*` (0/+10 dB) | `Δ dB` vs anc | `SAR` `tang0.25`/`ax0.5`/`D2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hem_clot_cur_5000` | `0.0610` | `0.0904` | `0.05978` | `0.05246` | `87.7` | `-43.62` | `64.47` | `65.60` | `47.54/57.54` | `+0.00` | `42.7/70.9/0.54` |
| `hem_clot_yang16_cd_abs` | `0.0644` | `0.0846` | `0.04031` | `0.03465` | `86.0` | `-29.81` | `67.89` | `69.21` | `51.14/61.14` | `-3.42` | `28.2/46.9/0.36` |
| `hem_clot_yang16_4ab_abs` | `0.0606` | `0.0807` | `0.04433` | `0.03865` | `87.2` | `-35.35` | `67.07` | `68.26` | `50.20/60.20` | `-2.60` | `31.5/52.3/0.40` |
| `hem_clot_yang16_cd_wmscaled` | `0.1579` | `0.1532` | `0.04591` | `0.03948` | `86.0` | `-19.41` | `66.76` | `68.07` | `50.01/60.01` | `-2.29` | `32.2/53.4/0.41` |
| `hem_fresh_gabriel` | `0.4722` | `0.4335` | `0.04269` | `0.02126` | `49.8` | `-3.73` | `67.39` | `73.45` | `55.39/65.39` | `-2.92` | `17.3/28.7/0.22` |
| `gbm_cur_disp_p25_er15` | `0.2569` | `0.2744` | `0.02549` | `0.01880` | `73.8` | `-4.56` | `71.87` | `74.52` | `56.45/66.45` | `+0.00` | `15.3/25.4/0.19` |
| `gbm_rasool_wm_matched_er15` | `0.2569` | `0.2591` | `0.01627` | `0.01129` | `69.4` | `-4.50` | `75.77` | `78.95` | `60.89/70.89` | `-3.90` | `9.2/15.3/0.12` |
| `gbm_rasool_wm_matched_er218` | `0.2573` | `0.2596` | `0.01564` | `0.01042` | `66.6` | `-4.16` | `76.11` | `79.64` | `61.58/71.58` | `-4.24` | `8.5/14.1/0.11` |
| `gbm_rasool_solid_flat_er15` | `0.3103` | `0.2702` | `0.04143` | `0.02276` | `54.9` | `-4.39` | `67.65` | `72.86` | `54.80/64.80` | `+4.22` | `18.5/30.8/0.23` |
| `gbm_rasool_solid_flat_er218` | `0.3105` | `0.2707` | `0.04062` | `0.02220` | `54.6` | `-3.68` | `67.82` | `73.07` | `55.01/65.01` | `+4.05` | `18.1/30.0/0.23` |
| `gbm_rasool_perinec_flat_er145` | `0.2201` | `0.1809` | `0.03919` | `0.02247` | `57.3` | `-4.00` | `68.14` | `72.97` | `54.91/64.91` | `+3.74` | `18.3/30.4/0.23` |
| `edema_cur_140hz_anchor` | `0.0290` | `0.0095` | `0.02563` | `0.01626` | `63.4` | `-63.32` | `71.83` | `75.78` | `57.72/67.72` | `+0.00` | `13.2/22.0/0.17` |
| `edema_moderate_030_flat` | `0.2571` | `0.2174` | `0.04111` | `0.02321` | `56.5` | `-5.35` | `67.72` | `72.69` | `54.63/64.63` | `+4.10` | `18.9/31.4/0.24` |
| `edema_plasma_proxy_071` | `0.4756` | `0.4362` | `0.04531` | `0.02410` | `53.2` | `-4.67` | `66.88` | `72.36` | `54.30/64.30` | `+4.95` | `19.6/32.6/0.25` |
| `ischemic_cytotoxic_yang16_cd` | `0.0460` | `0.0411` | `0.00563` | `0.00340` | `60.4` | `-0.17` | `84.99` | `89.38` | `71.32/81.32` | `-13.17` | `2.8/4.6/0.03` |

### `G2b opp_unique_d8` — `30 mm front` & `20 mm left_Y+` (edema/ischemic)

| `diam/loc` | `case_id` | `fdC_sub` (%) | `fdC_proj` (%) | `Ret%` | `phase` (°) | `SNR₀p` (dB) | `K=64*` (0/+10 dB) | `Δ dB` vs anc | `SAR` `tang0.25`/`ax0.5`/`D2` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `30front` | `hem_clot_cur_5000` | `0.08819` | `0.06485` | `73.5` | `-64.70` | `63.76` | `45.70/55.70` | `+0.00` | `52.8/87.7/0.67` |
| `30front` | `hem_clot_yang16_cd_abs` | `0.05878` | `0.03994` | `67.9` | `-45.03` | `67.97` | `49.91/59.91` | `-3.52` | `32.5/54.0/0.41` |
| `30front` | `hem_clot_yang16_4ab_abs` | `0.06493` | `0.04634` | `71.4` | `-55.19` | `66.68` | `48.62/58.62` | `-2.66` | `37.7/62.7/0.48` |
| `30front` | `hem_clot_yang16_cd_wmscaled` | `0.06211` | `0.05199` | `83.7` | `-21.17` | `65.68` | `47.62/57.62` | `-3.05` | `42.4/70.3/0.53` |
| `30front` | `hem_fresh_gabriel` | `0.08983` | `0.04090` | `45.5` | `-3.23` | `67.76` | `49.70/59.70` | `+0.16` | `33.3/55.3/0.42` |
| `30front` | `gbm_cur_disp_p25_er15` | `0.03306` | `0.02220` | `67.1` | `-4.16` | `73.07` | `55.01/65.01` | `+0.00` | `18.1/30.0/0.23` |
| `30front` | `gbm_rasool_wm_matched_er15` | `0.02035` | `0.01488` | `73.1` | `-4.06` | `76.55` | `58.48/68.48` | `-4.22` | `12.1/20.1/0.15` |
| `30front` | `gbm_rasool_wm_matched_er218` | `0.01845` | `0.01321` | `71.6` | `-3.75` | `77.58` | `59.52/69.52` | `-5.07` | `10.8/17.9/0.14` |
| `30front` | `gbm_rasool_solid_flat_er15` | `0.08054` | `0.03946` | `49.0` | `-3.85` | `68.08` | `50.01/60.01` | `+7.73` | `32.1/53.4/0.41` |
| `30front` | `gbm_rasool_solid_flat_er218` | `0.07917` | `0.03744` | `47.3` | `-3.20` | `68.53` | `50.47/60.47` | `+7.58` | `30.5/50.6/0.38` |
| `30front` | `gbm_rasool_perinec_flat_er145` | `0.07233` | `0.03504` | `48.4` | `-3.50` | `69.11` | `51.05/61.05` | `+6.80` | `28.5/47.4/0.36` |
| `30front` | `edema_cur_140hz_anchor` | `0.04180` | `0.02106` | `50.4` | `-9.80` | `73.53` | `55.47/65.47` | `+0.00` | `17.2/28.5/0.22` |
| `30front` | `edema_moderate_030_flat` | `0.07727` | `0.03897` | `50.4` | `-4.67` | `68.19` | `50.12/60.12` | `+5.34` | `31.7/52.7/0.40` |
| `30front` | `edema_plasma_proxy_071` | `0.09471` | `0.04845` | `51.2` | `-4.18` | `66.29` | `48.23/58.23` | `+7.10` | `39.5/65.5/0.50` |
| `30front` | `ischemic_cytotoxic_yang16_cd` | `0.00969` | `0.00356` | `36.8` | `-1.65` | `88.96` | `70.90/80.90` | `-12.69` | `2.9/4.8/0.04` |
| `20left_Y+` | `edema_cur_140hz_anchor` | `0.01607` | `0.01029` | `64.1` | `-7.76` | `79.75` | `61.69/71.69` | `+0.00` | `8.4/13.9/0.11` |
| `20left_Y+` | `edema_moderate_030_flat` | `0.02621` | `0.01589` | `60.6` | `-5.58` | `75.98` | `57.91/67.91` | `+4.25` | `12.9/21.5/0.16` |
| `20left_Y+` | `edema_plasma_proxy_071` | `0.02713` | `0.01615` | `59.5` | `-4.98` | `75.83` | `57.77/67.77` | `+4.55` | `13.2/21.8/0.17` |
| `20left_Y+` | `ischemic_cytotoxic_yang16_cd` | `0.00449` | `0.00263` | `58.5` | `-3.27` | `91.61` | `73.55/83.55` | `-11.07` | `2.1/3.6/0.03` |

## 3. Dipole vs 3D FVM Reconciliation (`30 mm center` & `front`)

> *Note on phase convention:* `lit_pathology_report.md` reports `∠ΔC = ∠[C(100k)−C(10k)]` (complex-plane angle of dipole shift), whereas `fvm3d_complex.py` reports `∠proj(ΔV₁₀k, ΔV₁₀₀k)` (phase rotation of lesion voltage shift from `10` to `100 kHz`). Compare `Δ dB` directly across methods and compare phase *separations* within each convention.

| `case_id` | Dipole `Δ dB` (vs WM) | `lit_report` `Δ dB` | `G2a ctr` 3D `Δ dB` | `G2a frt` 3D `Δ dB` | `G2b ctr` 3D `Δ dB` | `3D−Dip` (`G2a ctr`) | Dipole `∠ΔC` | `G2a ctr` `∠proj` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `hem_clot_cur_5000` | `+0.00` | `+0.00` | `+0.00` | `+0.00` | `+0.00` | `+0.00` | `+114.5°` | `-43.29°` |
| `hem_clot_yang16_cd_abs` | `-3.55` | `-3.54` | `-3.43` | `-3.53` | `-3.42` | `+0.12` | `+125.8°` | `-29.54°` |
| `hem_clot_yang16_4ab_abs` | `-2.72` | `-2.72` | `-2.60` | `-2.66` | `-2.60` | `+0.12` | `+119.4°` | `-35.06°` |
| `hem_clot_yang16_cd_wmscaled` | `-3.02` | `—` | `-2.50` | `-3.13` | `-2.29` | `+0.53` | `+80.4°` | `-19.17°` |
| `hem_fresh_gabriel` | `-8.54` | `—` | `-4.09` | `+0.22` | `-2.92` | `+4.44` | `-174.1°` | `-3.62°` |
| `gbm_cur_disp_p25_er15` | `+0.00` | `+0.00` | `+0.00` | `+0.00` | `+0.00` | `+0.00` | `-29.9°` | `-4.43°` |
| `gbm_rasool_wm_matched_er15` | `-6.79` | `-7.69` | `-5.53` | `-4.80` | `-3.90` | `+1.26` | `-97.3°` | `-4.37°` |
| `gbm_rasool_wm_matched_er218` | `-8.98` | `—` | `-6.06` | `-5.81` | `-4.24` | `+2.91` | `-97.6°` | `-4.03°` |
| `gbm_rasool_solid_flat_er15` | `+8.09` | `+8.03` | `+4.05` | `+8.31` | `+4.22` | `-4.04` | `-171.7°` | `-4.26°` |
| `gbm_rasool_solid_flat_er218` | `+7.95` | `—` | `+3.86` | `+8.18` | `+4.05` | `-4.09` | `-175.7°` | `-3.55°` |
| `gbm_rasool_perinec_flat_er145` | `+9.02` | `+9.07` | `+3.79` | `+7.38` | `+3.74` | `-5.23` | `-175.3°` | `-3.87°` |
| `edema_cur_140hz_anchor` | `+0.00` | `+0.00` | `+0.00` | `+0.00` | `+0.00` | `+0.00` | `-177.3°` | `-64.92°` |
| `edema_moderate_030_flat` | `+1.85` | `—` | `+3.69` | `+5.35` | `+4.10` | `+1.84` | `-169.3°` | `-5.22°` |
| `edema_plasma_proxy_071` | `-1.77` | `-1.77` | `+3.94` | `+7.13` | `+4.95` | `+5.71` | `-163.9°` | `-4.56°` |
| `ischemic_cytotoxic_yang16_cd` | `-11.89` | `—` | `-14.11` | `-12.83` | `-13.17` | `-2.22` | `-178.8°` | `+0.06°` |

### Key Reconciliation Findings (Computed From Exact 3D FVM Outputs)

1. **Did the `0.67× WM` cross-species fix change `hem_clot`?** Yes — relative to `hem_clot_cur_5000` (`G2a ctr`: `0.04443%`, `phase=-43.29°`), `hem_clot_yang16_cd_abs` shifts `-3.43 dB` (dipole `-3.55 dB`, `phase=-29.54°`), whereas `hem_clot_yang16_cd_wmscaled` (`σ=0.04665→0.05495 S/m`) shifts **`-2.50 dB`** (`0.03332%`, `SNR₀p=70.87 dB`, `phase=-19.17°`; `G2b ctr`: `-2.29 dB`, `SNR₀p=68.07 dB`). Because the `0.67×` rabbit-ratio conductivity stays strictly below human `WM` at *both* `10` and `100 kHz` (`σ₁₀/σ_WM=0.671`, `σ₁₀₀/σ_WM=0.671`), it **removes the artificial sign crossover** (`+12.55% → −1.16%`) and changes `∠proj` vs `cur_5000`.
2. **Did `ε_r = 2.18× GM` rescue `GBM WM-matched` dispersion cancellation?** **No** — compare `gbm_rasool_wm_matched_er15` (`G2a ctr`: **`-5.53 dB`**, `SNR₀p=82.20 dB`, `phase=-4.37°`) vs `gbm_rasool_wm_matched_er218` (`G2a ctr`: **`-6.06 dB`**, `SNR₀p=82.86 dB`, `phase=-4.03°`): raising `ε_r` to `2.18× GM` causes a **further `-0.53 dB` drop** (`G2b ctr`: `-0.34 dB`; dipole `-2.18 dB`). Meanwhile, flat-`σ` Rasool cases (`0.369` / `0.260`) shift `+4.05` / `+3.86` / `+3.79 dB` (`G2a ctr`) relative to `gbm_cur_disp_p25_er15` (`-4.43°`), and `+8.31` / `+8.18` / `+7.38 dB` at `G2a front`.
3. **Does `hem_clot` vs `GBM` vs `edema` phase separation hold in 3D (`G2a 30 ctr`)?** `hem_clot` brackets span **`-43.29°` to `-19.17°`** (fresh blood `-3.62°`); `GBM` brackets span **`-4.43°` to `-3.55°`** (strongly dependent on unverified `σ` slope); `vasogenic_edema` (`cur` `-64.92°`, `plasma` `-4.56°`) stays distinct from the cytotoxic/ischemic rabbit GM control (`+0.06°`).

## 4. Final `#4B` Hardware Target Envelope Table (`post-P⊥`, `J_pos_plus_zprop r=48`)

| Geom (`DR`) | Pathology Group | Opt `SNR₀p` (`0/+10 dB`) | Med `SNR₀p` (`0/+10 dB`) | Cons `SNR₀p` (`0/+10 dB`) | Cons `K=16*` (`0/+10 dB`) | Cons `K=64*` (`0/+10 dB`) | `SAR` `tang0.25` (opt–con) | `SAR` `ax0.5` (opt–con) | `SAR` `D2` (opt–con) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `G2a` (`17.1 dB`) | hem_clot (all 4 clot brackets, 30mm) | `66.9/76.9` | `70.4/80.4` | `72.6/82.6` | `60.6/70.6` | `54.6/64.6` | `85.7–44.6` | `69.0–35.9` | `0.60–0.31` |
| `G2a` (`17.1 dB`) | hem_fresh (Gabriel blood, 30mm) | `67.8/77.8` | `71.3/81.3` | `74.8/84.8` | `62.8/72.8` | `56.7/66.7` | `77.9–34.7` | `62.7–27.9` | `0.54–0.24` |
| `G2a` (`17.1 dB`) | GBM (all 6 brackets incl. WM-match, 30mm) | `68.3/78.3` | `75.5/85.5` | `82.9/92.9` | `70.8/80.8` | `64.8/74.8` | `73.0–13.7` | `58.8–11.0` | `0.51–0.10` |
| `G2a` (`17.1 dB`) | GBM (excl. WM-match, 30mm) | `68.3/78.3` | `74.4/84.4` | `77.4/87.4` | `65.4/75.4` | `59.4/69.4` | `73.0–25.6` | `58.8–20.6` | `0.51–0.18` |
| `G2a` (`17.1 dB`) | vasogenic_edema (3 cases, 30mm) | `66.6/76.6` | `73.8/83.8` | `77.9/87.9` | `65.8/75.8` | `59.8/69.8` | `89.3–24.3` | `71.8–19.6` | `0.62–0.17` |
| `G2a` (`17.1 dB`) | vasogenic_edema (3 cases, 20mm left_Y+) | `79.1/89.1` | `79.5/89.5` | `83.5/93.5` | `71.5/81.5` | `65.4/75.4` | `21.1–12.7` | `17.0–10.3` | `0.15–0.09` |
| `G2a` (`17.1 dB`) | ischemic_cytotoxic_ctrl (Yang16 GM, 30mm) | `88.6/98.6` | `90.5/100.5` | `92.5/102.5` | `80.5/90.5` | `74.4/84.4` | `7.1–4.5` | `5.7–3.6` | `0.05–0.03` |
| `G2b` (`31.9 dB`) | hem_clot (all 4 clot brackets, 30mm) | `63.8/73.8` | `67.3/77.3` | `69.2/79.2` | `57.2/67.2` | `51.1/61.1` | `52.8–28.2` | `87.7–46.9` | `0.67–0.36` |
| `G2b` (`31.9 dB`) | hem_fresh (Gabriel blood, 30mm) | `67.8/77.8` | `70.6/80.6` | `73.5/83.5` | `61.4/71.4` | `55.4/65.4` | `33.3–17.3` | `55.3–28.7` | `0.42–0.22` |
| `G2b` (`31.9 dB`) | GBM (all 6 brackets incl. WM-match, 30mm) | `68.1/78.1` | `73.1/83.1` | `79.6/89.6` | `67.6/77.6` | `61.6/71.6` | `32.1–8.5` | `53.4–14.1` | `0.41–0.11` |
| `G2b` (`31.9 dB`) | GBM (excl. WM-match, 30mm) | `68.1/78.1` | `72.9/82.9` | `74.5/84.5` | `62.5/72.5` | `56.5/66.5` | `32.1–15.3` | `53.4–25.4` | `0.41–0.19` |
| `G2b` (`31.9 dB`) | vasogenic_edema (3 cases, 30mm) | `66.3/76.3` | `72.5/82.5` | `75.8/85.8` | `63.7/73.7` | `57.7/67.7` | `39.5–13.2` | `65.5–22.0` | `0.50–0.17` |
| `G2b` (`31.9 dB`) | vasogenic_edema (3 cases, 20mm left_Y+) | `75.8/85.8` | `76.0/86.0` | `79.7/89.7` | `67.7/77.7` | `61.7/71.7` | `13.2–8.4` | `21.8–13.9` | `0.17–0.11` |
| `G2b` (`31.9 dB`) | ischemic_cytotoxic_ctrl (Yang16 GM, 30mm) | `89.0/99.0` | `89.2/99.2` | `89.4/99.4` | `77.3/87.3` | `71.3/81.3` | `2.9–2.8` | `4.8–4.6` | `0.04–0.03` |

*\*`K=16` (`−12.04 dB`) and `K=64` (`−18.06 dB`) are ideal white-noise analytical lower bounds only. `SAR D2` reflects healthy `D2_spongiosa_mm` calibrated with `D1` `c_i` (subject-specificity limit).*

## 5. Plots

- [`plots/exp1_hem_clot_3d_sensitivity.png`](plots/exp1_hem_clot_3d_sensitivity.png) (`158.5 KiB`)
- [`plots/exp2_gbm_dispersion_and_er_sensitivity.png`](plots/exp2_gbm_dispersion_and_er_sensitivity.png) (`171.8 KiB`)
- [`plots/exp3_edema_vs_ischemic_and_pperp.png`](plots/exp3_edema_vs_ischemic_and_pperp.png) (`156.4 KiB`)
- [`plots/exp4_4b_snr_envelope_summary.png`](plots/exp4_4b_snr_envelope_summary.png) (`157.1 KiB`)
- Total plot payload: **`643.8 KiB`** (`< 2 MB`).
