# `eidors_pipeline/demo_outputs/` — Index & Provenance Guide

Indeks ringkas untuk seluruh berkas di `eidors_pipeline/demo_outputs/` (branch `exp/ring-2cls-ablation`, diperbarui `2026-12-30`).
Semua berkas `*.json`, `twin_3d_*.png`, `real_anatomies_overview*.png`, dan `gate0_pathologies_2d_samples.png` dibiarkan di jalur asalnya karena dirujuk secara langsung oleh skrip, dokumen, atau rantai audit paritas.

> **Catatan cakupan umum (wajib dibaca bersama angka apa pun):**
> - Seluruh evaluasi TinyML bersifat `IN_SILICO_3D_CEM`, `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`, `SANDBOX_SINGLE_GEOMETRY`, `NON_CLINICAL_PHANTOM`, dan `MCU_NOT_YET_TESTED`.
> - Aset anatomi `BodyParts3D` (ekstremitas & referensi torso) tunduk pada atribusi **`BodyParts3D CC BY-SA 2.1 JP`**.
> - **Jangan** mencampur metrik pipeline lama `*_gate0.npz` (`multimode_summary.json`, `legacy_multimode/*.png`) dengan pipeline `gate0_dual/*.npz`.

---

## 1. Current Active Outputs (`exp/ring-2cls-ablation`)

| File | Generator / Source Dataset | Scope & Status | Dirujuk Oleh |
|---|---|---|---|
| `gate0_ring_b1_w15_w3a_post_apply_summary.json` | Validasi ulang `src/circ_cnn_shared.py` (`B1_w15` + `W3a_wn_q95_max`) pada `gate0_dual/*.npz` (`ring_g2a` 10 pasangan + 150 *fit* `LOOSV`) | **Current** (`exp/ring-2cls-ablation @ c78a054`). `DUAL_FD_PLUS_ALPHA_V2_RES`, `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`, `SANDBOX_SINGLE_GEOMETRY`, `NON_CLINICAL_PHANTOM`, `MCU_NOT_YET_TESTED`. | `AUDIT.md` |

## 2. Active Unchanged Baselines & Parity Anchors

| File | Generator / Source Dataset | Scope & Status | Dirujuk Oleh |
|---|---|---|---|
| `gate0_post_fix_summary.json` | Benchmark 18 run `gate0_dual/*.npz` pada `main @ 8e010af` (pasca-fix `rel_order`, `2cls >= 0.5`, audit planar) | **Baseline** (satu-satunya baseline aktif **`planar_4x4` 8 run** + anchor paritas `legacy` `ring_g2a`). `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `SANDBOX_SINGLE_GEOMETRY`, `NON_CLINICAL_PHANTOM`, `MCU_NOT_YET_TESTED`. | `AUDIT.md`, `eit_audit/progress.md`, `exp_ring_2cls_ablation.py`, `exp_ring_wnfpr_ablation.py`, JSON post-apply |

## 3. Historical / Ablation Audit Records

| File | Generator / Source Dataset | Scope & Status | Dirujuk Oleh |
|---|---|---|---|
| `gate0_ring_b1_w15_post_apply_summary.json` | Post-apply `B1_w15` + `th_policy="legacy"` pada `gate0_dual/*.npz` (`ring_g2a`) | **Ablation/Audit** — anchor paritas `b1_w15` + `legacy` sebelum `W3a_wn_q95_max`. Termasuk `SYNTHETIC_SENSITIVITY_CHECK`. | `AUDIT.md`, `eit_audit/progress.md`, `exp_ring_wnfpr_ablation.py`, `ring_wnfpr_ablation_summary.json` |
| `ring_2cls_ablation_summary.json` | `eidors_pipeline/exp_ring_2cls_ablation.py` pada `gate0_dual/*.npz` (`ring_g2a`) | **Ablation/Audit** — ablasi `2-class` (`C0` s.d. `B1_clip_rho`, 150 *fit* `LOOSV`, `shuffled_label`, `SYNTHETIC_SENSITIVITY_CHECK`). | `AUDIT.md`, `exp_ring_2cls_ablation.py` |
| `ring_wnfpr_ablation_summary.json` | `eidors_pipeline/exp_ring_wnfpr_ablation.py` pada `gate0_dual/*.npz` (`ring_g2a`) | **Ablation/Audit** — ablasi `wnFPR` `W0..W6` (`900` *fit* `LOOSV`, `n=2,000` / `5,000`, `SYNTHETIC_SENSITIVITY_CHECK`). | `AUDIT.md`, `eit_audit/progress.md`, `exp_ring_wnfpr_ablation.py` |

## 4. Asset / Geometry & 3D Physics Visuals

| File | Generator / Source Dataset | Scope & Status | Dirujuk Oleh |
|---|---|---|---|
| `twin_3d_cranial_ring.png` | `render_3d_digital_twin.m` + `verify_dual_sensors_physics.py` (`dual_sensors_viz.mat`, `SAH262.mat`) | **Asset/Geometry** — potensial `3D FVM-CEM` `100 kHz` (`ring_g2a`, `reciprocity = 1.88e-09`, `n_act = 26,028`, grid visualisasi terpisah dari `gate0_cranial_ring.npz` `18,462`). Tidak menampilkan metrik `bal2`/`wnFPR`. | `render_3d_digital_twin.m` |
| `twin_3d_thorax_ring.png` | `render_3d_digital_twin.m` + `verify_dual_sensors_physics.py` (`Zenodo 11047831` / `BodyParts3D`) | **Asset/Geometry** — `ring_g2a`, `100 kHz`, `reciprocity = 2.62e-09`, `n_act = 34,831`. **`BodyParts3D CC BY-SA 2.1 JP`**. | `render_3d_digital_twin.m` |
| `twin_3d_breast_planar.png` | `render_3d_digital_twin.m` + `verify_dual_sensors_physics.py` (`Zenodo 5887359 / PHENOMENO`) | **Asset/Geometry** — `planar_4x4`, `100 kHz`, `reciprocity = 9.15e-10`, `n_act = 21,341`, tumor IDC asli (`label=64`). `NON_CLINICAL_PHANTOM`. | `render_3d_digital_twin.m` |
| `twin_3d_calf_dual.png` | `render_3d_digital_twin.m` + `verify_dual_sensors_physics.py` (`BodyParts3D`) | **Asset/Geometry** — perbandingan medan `ring_g2a` (`1.82e-09`) vs `planar_4x4` (`9.49e-10`). **`BodyParts3D CC BY-SA 2.1 JP`**. | `render_3d_digital_twin.m` |
| `twin_3d_thigh_dual.png` | `render_3d_digital_twin.m` + `verify_dual_sensors_physics.py` (`BodyParts3D`) | **Asset/Geometry** — perbandingan medan `ring_g2a` (`9.33e-10`) vs `planar_4x4` (`8.58e-10`). **`BodyParts3D CC BY-SA 2.1 JP`**. | `render_3d_digital_twin.m` |
| `twin_3d_forearm_dual.png` | `render_3d_digital_twin.m` + `verify_dual_sensors_physics.py` (`BodyParts3D`) | **Asset/Geometry** — perbandingan medan `ring_g2a` (`1.97e-09`) vs `planar_4x4` (`1.45e-09`). **`BodyParts3D CC BY-SA 2.1 JP`**. | `render_3d_digital_twin.m` |
| `real_anatomies_overview.png` | `prepare_real_anatomies.py` (`data/anatomies/*.npz`) | **Asset/Geometry** — irisan bidang sabuk dari volume voxel **eksak** yang dipakai `generate_gate0_dual.py` (mis. `thorax` `(54, 37, 29)` @ `8.0 mm`, `x=[-190,186]`, `y=[-220,44]`). **`BodyParts3D CC BY-SA 2.1 JP`**. | `prepare_real_anatomies.py` |
| `real_anatomies_overview_hr.png` | `render_highres_anatomies.py` (`data/anatomies_hr/*_hr.npz`) | **Asset/Geometry — CAVEAT (`thorax_hr`)**: panel 2 (`thorax_hr.npz`, `2.0 mm`, `z=1235 mm`) terpotong `~42–50 mm` pada tepi tubuh (`x=[-140,138]`, `y=[-216,2]`) akibat filter *connected component* di `render_highres_anatomies.py`. **Perlu perbaikan skrip** sebelum dipakai sebagai bukti publik. | `render_highres_anatomies.py`, `GATE0_DATASET_HANDOFF.md` |
| `gate0_pathologies_2d_samples.png` | `render_gate0_2d_catalog.py` (`anatomies_hr/*_hr.npz` + `gate0_dual/*.npz`) | **Stale / Misleading (panel 2 Thorax)** — mewarisi *clipping* `thorax_hr.npz`, sehingga lesi `pleural_effusion` (`-78.2, 20.4, 1242.0`, sebenarnya `label=1` di `anatomies/thorax.npz`) dan elektroda tampak berada di luar siluet tubuh. **Jangan dipakai sebagai bukti visual tanpa perbaikan `thorax_hr.npz`.** | `render_gate0_2d_catalog.py` |

## 5. Legacy / Separate-Pipeline Outputs

| File | Generator / Source Dataset | Scope & Status | Dirujuk Oleh |
|---|---|---|---|
| `gate0_validation_summary.json` | `eidors_pipeline/run_gate0_dual_eval.py` (default `--out-json`) pada `cranial_ring` (`gate0_dual`, pra-fix) | **Legacy / Stale** — smoke test pra-fix (`bal2_i8 = 0.5` akibat bug lama ambang `>= 0.0` pada probabilitas sigmoid). Dibiarkan di tempat karena masih menjadi default `--out-json` di `run_gate0_dual_eval.py:532`. | `run_gate0_dual_eval.py` |
| `multimode_summary.json` | `scripts/demo_mri_vs_eit.py` pada dataset lama `data/*_gate0.npz` (`cranial`, `extremity`, `thorax`) | **Legacy / Separate Pipeline** — **bukan** `gate0_dual` (`AUROC 0.880/0.845/0.773`, `Recall 0.74/0.56/0.29`, `Spec 0.93/0.96/1.00`). Dibiarkan di tempat karena jalur output di-hardcode di `scripts/demo_mri_vs_eit.py:322`. | `scripts/demo_mri_vs_eit.py` |
| `legacy_multimode/demo_cranial_mri_vs_eit.png` | `scripts/demo_mri_vs_eit.py` pada `cranial_gate0.npz` | **Legacy / Separate Pipeline** — dipindahkan dari root `demo_outputs/` (`0` referensi literal di repo) agar tidak tertukar dengan hasil `gate0_dual`. | (none; pola dinamis `demo_{m}_mri_vs_eit.png`) |
| `legacy_multimode/demo_extremity_mri_vs_eit.png` | `scripts/demo_mri_vs_eit.py` pada `extremity_gate0.npz` (elips vektor sintetis) | **Legacy / Separate Pipeline** — dipindahkan dari root `demo_outputs/` (`0` referensi literal di repo). | (none; pola dinamis `demo_{m}_mri_vs_eit.png`) |
| `legacy_multimode/demo_thorax_mri_vs_eit.png` | `scripts/demo_mri_vs_eit.py` pada `thorax_gate0.npz` | **Legacy / Separate Pipeline** — dipindahkan dari root `demo_outputs/` (`0` referensi literal di repo). | (none; pola dinamis `demo_{m}_mri_vs_eit.png`) |
