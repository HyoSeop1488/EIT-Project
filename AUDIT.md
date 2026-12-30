# AUDIT: Diagnosis, Solusi & Validasi `bal2` dan `wnFPR` pada `ring_g2a`

> **Snapshot:** Cabang `exp/ring-2cls-ablation` (di atas `3d1dab3` / `f9d4c9b`; perubahan opt-in `W3a_wn_q95_max` dan pembaruan dokumen ini belum di-*push* dan belum di-*merge* ke `main @ 774a54b`).  
> **Batas Ruang Lingkup:** Seluruh angka berasal dari simulasi lokal dan berkas JSON di repositori (`SANDBOX_SINGLE_GEOMETRY`, `NON_CLINICAL_PHANTOM`, `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`, `MCU_NOT_YET_TESTED`, `SYNTHETIC_SENSITIVITY_CHECK`).

---

## 1. Ringkasan Singkat (TL;DR)

Dua persoalan pada model sabuk melingkar **`CircCNN_shared_H8`** (`SharedEquivCircCNN`, sensor `ring_g2a`) **kini keduanya sudah diterapkan secara *opt-in*** dan tervalidasi ulang pada `5-fold` *subject-disjoint* `LOOSV` (`3` *seed*, `150` *fit*). Pertama, akurasi pembeda jenis kelainan **`bal2`** (*balanced accuracy* kelas `0` *resistive* vs kelas `1` *conductive*, target `>= 0.85`) ditangani oleh preset konfigurasi **`B1_w15`** (`ci_clip_abs=1.2`, `use_rho_perp=True`, `w_2cls=1.5` — commit `f9d4c9b`, **bukan** model baru), yang menaikkan rata-rata `bal2_i8` dari **`85.93%` (`min 60.94%`)** menjadi **`97.43%` (`min 89.84%`)**. Kedua, peringatan alarm palsu derau putih **`wnFPR`** (`> 10%`) — yang **terbukti bukan disebabkan oleh `B1_w15`**, melainkan oleh varians kuantil `np.quantile(va_null, 0.95)` pada `n = 64` — kini ditangani oleh kebijakan ambang kalibrasi *opt-in* **`W3a_wn_q95_max`** = `max(conformal_95(va_null), Q_0.95(wn_cal[n=500]))` dengan *seed* kalibrasi terpisah (`0/150` *flag* `LOOSV`, `0/10` *flag* *locked* `sid=4`, `Spec 95.90%`, `0 B`, `0 MACs`). Default *legacy* di `src/` dan CLI tetap tidak berubah (`max|Δ| = 0.000000`).

---

## 2. Apa Masalahnya

1. **Celah `bal2` (`2-class`) pada `ring_g2a` (Sudah Diatasi *Opt-In*):**
   Pada *baseline* `gate0_post_fix_summary.json` (`main @ 774a54b`, *split* uji `sid=4`), deteksi ada/tidaknya anomali sudah sangat kuat (`AUROC 0.9884–1.0000`), tetapi **4 dari 10** pasangan gagal membedakan jenis kelainan di atas `0.85`:
   - `thigh_ring`: `0.7734` (`opp_unique_d8`), `0.7969` (`skip5_d6`)
   - `forearm_ring`: `0.7656` (`opp_unique_d8`), `0.7109` (`skip5_d6`)
   Pola yang sama bertahan pada `150` *fit* `LOOSV` (`C0_baseline` rata-rata `thigh 0.7969/0.7979`, `forearm 0.7042/0.6937`), bukan kebetulan pada 1 subjek.

2. **Peringatan `wnFPR Flag` (`> 10%`) pada `ring_g2a` (Sudah Diatasi *Opt-In*):**
   Saat diuji ulang dengan *white noise* berjumlah besar (`n = 2,000` pada `LOOSV`, `n = 5,000` pada *locked* `sid=4`), sebagian kecil *fit* memicu `wnFPR > 10%`. Yang penting: **masalah ini tidak diciptakan oleh `B1_w15`**. Pada `150` *fit* `LOOSV` dengan *seed* identik di `ring_wnfpr_ablation_summary.json`, **`C0_baseline` justru memicu lebih banyak *flag* (`19/150` eval, `19/150` *unseen*, maks `16.45%`)** dibanding `B1_clip_rho` (`11/150` eval, `13/150` *unseen*, maks `24.60%`) maupun `B1_w15` (`10/150` eval, `13/150` *unseen*, maks `14.70%`). Pada *locked* `sid=4` (`n = 2,000` dan `n = 5,000`), `B1_w15` memunculkan `2/10` *flag* tipis (`cranial_ring skip5`: `12.25%` / `11.88%`; `thigh_ring skip5`: `10.75%` / `12.00%`).

---

## 3. Apa Root Cause-nya

### A. Untuk `bal2` (`2-class`)
- **Penyebab utama 1 — Ambiguitas fase `ddv_fd_c` di jaringan `tissue_bg`:** Fitur *baseline* hanya memakai selisih frekuensi terkalibrasi (`ddv_fd_c`). Pada `configs/dielectric_multimode.json`, rasio latar `tissue_bg` (`g2/g1 = 1.0056 - 0.0009j`) membuat residual terlinierisasi `g2 - c_bg * g1` untuk `hematoma_clotted` (kelas `0`: **`+82.1°`**) dan `hematoma_fresh` (kelas `1`: **`+92.3°`**) hanya terpisah **`10.2°`** (`soft_tissue_edema`: `+49.1°`). Sebaliknya, rasio dispersi-terhadap-statis `rho_perp` memisahkan rata-rata arah fase kelas `0` vs kelas `1` sejauh **`163.8°`** pada `thigh_ring` (`-99.5°` vs `+64.3°`) dan **`164.5°`** pada `forearm_ring` (`-99.4°` vs `+65.1°`).
- **Penyebab utama 2 — Lonjakan `|c_i|` pada `forearm_ring`:** Nilai `max|c_i|` terukur langsung dari `.npz` melonjak hingga **`2.114..3.918`** (`opp_unique_d8`) dan **`1.379..3.246`** (`skip5_d6`), jauh di atas `thigh_ring` (`1.015..1.021`), sehingga memperbesar *noise* pada kanal *zero-crossing*.
- **Faktor sekunder:** `best_val_loss` berhenti dini mengikuti penurunan *head* lokasi (`s8`), dan *validation loss* di `src/circ_cnn_shared.py:955` memakai `pos_weight_2cls=1.0`.
- **Terbukti bukan penyebab:** Bukan *bug* `class weighting` saat training (`src/circ_cnn_shared.py:891` sudah menghitung `pos_wc` dan meneruskannya ke loss), bukan urutan kanal `rel_order` atau ambang `>= 0.5` (sudah beres di `main @ 8e010af`), bukan *outlier* `sid=4`, bukan kerusakan kuantisasi `int8_sim`, dan bukan *data leakage* (uji *shuffled-label* pada `thigh`/`forearm` jatuh ke `bal2 0.3203–0.5625`).

### B. Untuk `wnFPR Flag`
- **Penyebab utama (`CONFIRMED_ROOT_CAUSE`):** Kalibrasi ambang *legacy* **`np.quantile(va_null, 0.95)`** pada `fit_null_thresholds` (`src/circ_cnn_shared.py:1023`) pada sampel validasi kecil **`n_va_null = 64`**. Secara teori, peluang salah deteksinya mengikuti **`Beta(4.15, 60.85)`** dengan rata-rata **`6.385% ± 3.009%`** dan peluang melewati `10%` sebesar **`12.04%`**. Korelasi `wnFPR` eval dengan `FPR` data uji nyata sangat kuat (`r = +0.71..+0.76`) maupun dengan *seed* *white-noise* baru (`r = +0.96..+0.98`, `mean|Δ| = 0.0057–0.0066`).
- **Terbukti bukan penyebab:** Bukan preset `B1_w15` (`C0` lebih banyak *flag*), bukan bias *inverted low-norm* (`prob_zero_max = 0.3832 < 0.50`, `corr(logit, norm) = +0.0528..+0.1993` pada *locked* `sid=4`, FPR `0.00%` di `0.00×–0.50×`), bukan ketidaksesuaian `preprocess_fn=None` (`wn_pp 5.82%` vs `wn_raw 5.73%`), dan bukan *drift* kuantisasi `int8_sim` (`5.73%` vs `fp64 5.74%`).
- **Faktor sekunder:** `fit_train_null_pperp(max_rank=12)` menangkap `41.8%` energi *noise* `m_tr` vs `20.8%` di `m_va`, tetapi mencabut/mengurangi `P⊥` tidak menyelesaikan *flag* (dan justru melemahkan proteksi *drift*).

---

## 4. Apa yang Sudah Dilakukan & Pilihan Solusi Terbaik

### A. `bal2` — **Sudah Diterapkan *Opt-In*: Preset `B1_w15` (`f9d4c9b`)**
> **Penting:** `B1_w15` adalah **preset konfigurasi *opt-in*** pada model **`CircCNN_shared_H8`** (`ci_clip_abs=1.2`, `use_rho_perp=True`, `rho_clip=5.0`, `w_2cls=1.5`, `extra_2cls_dim=2`), **bukan** model baru. Default *legacy* di `src/` tetap tidak berubah (paritas `0.000000`).

- **Komponen yang diubah (`f9d4c9b`):** `compute_rho_perp_2d` di `src/features.py`, `extra_2cls_dim` di `src/circ_cnn_shared.py`, `ci_clip_abs`/`use_rho_perp`/`rho_clip` di `src/multimode_pipeline.py`, dan flag `--ring-mode {legacy,b1_clip_rho,b1_w15}` di `eidors_pipeline/run_gate0_dual_eval.py`.
- **Evaluasi terhadap 5 kriteria & pesaing:**
  1. **Dampak tertinggi:** `bal2_i8` `LOOSV` (`150` *fit*) melonjak ke **`97.43%` (`min 89.84%`)**, mengalahkan `C0_baseline` (`85.93%`, `min 60.94%`) dan `B1_clip_rho` (`96.68%`, `min 85.16%`).
  2. **Perbandingan adil:** `A4c_clip_w15` (murni `fdEIT`, `0 B` tambahan) tetap gagal menembus `0.85` di `thigh` (`0.8083/0.8167`) dan `forearm` (`0.7797/0.7839`) serta memperlebar *gap* `forearm` (`+0.0970..+0.1080`). `B1_clip_rho` (`w_2cls=0.6`) memang melompat jauh, tetapi tertinggal dari `B1_w15` (`w_2cls=1.5`) pada `thorax` (`0.9333/0.9297` vs `0.9573/0.9531`) dan `forearm skip5` (`0.9490` vs `0.9688`).
  3. **Efek samping & biaya minimal:** Dibanding `C0`, metrik non-`bal2` rata-rata `LOOSV` stabil/membaik (`AUROC −0.02 pp`, `Recall +0.12 pp`, `Spec +0.10 pp`, `S8 +0.41 pp`, `PE −0.39 mm`, `weak5_rej −2.27 pp`, *gap* `tr→te` turun `+4.01 → +2.20 pp`), dan `wnFPR` tidak memburuk. Tambahan biaya hanya `+32 B` dan `+16` MACs (plus preprocessing `rho_perp`). **Kelemahan jujur:** kontrak fitur bergeser ke `DUAL_FD_PLUS_ALPHA_V2_RES` (tetap 4 array sama), `max|i8−fp64|` *2-class* naik pada `thigh`/`forearm` (`0.1411–0.2268` vs `C0` `0.1114`, meski rata-rata tetap `0.0002–0.0040`).
  4. **Tanpa *overengineering*:** Tidak menambah layer atau mengubah tulang punggung `H=8`; hanya *clipping*, 2 fitur skalar ke kepala `2-class`, dan bobot `w_2cls=1.5`.
  5. **Tervalidasi simulasi:** `150` *fit* `LOOSV`, *locked* `sid=4` (`10/10` `bal2 >= 87.50%`), *equivariance* `<= 1.11e-16`, uji *leakage*, dan uji sensitivitas *drift* sintetis.

### B. `wnFPR` — **Sudah Diterapkan *Opt-In*: Kebijakan Kalibrasi `W3a_wn_q95_max`**
> **Pemisahan peran yang jelas:** **`CircCNN_shared_H8`** = arsitektur model; **`B1_w15`** = preset fitur & bobot *loss* (`ci_clip_abs=1.2`, `use_rho_perp=True`, `w_2cls=1.5`); **`W3a_wn_q95_max`** = kebijakan ambang kalibrasi pasca-*training* (`max(conformal_95(va_null), Q_0.95(wn_cal[n=500]))`).

- **Komponen yang diubah (opt-in, belum di-*merge*):** `fit_w3a_wn_q95_max_threshold(...)` di `src/circ_cnn_shared.py:1360` (dengan penjaga `disjoint_from_seeds` agar *seed* kalibrasi tidak pernah bertabrakan dengan *seed* *training*/*audit*), flag CLI `--th-policy {legacy,w3a_wn_q95_max}` + `--wn-cal-n` di `eidors_pipeline/run_gate0_dual_eval.py`, dan `3` *unit test* baru di `tests/test_circ_cnn_shared.py`.
- **Dari `12` kebijakan kalibrasi dan `3` eksperimen pelatihan tambahan (`W5a/W5b`, `W6`) pada `900` *fit* `LOOSV` + `20` *fit* *locked* `sid=4`:**

- **Ditolak / dipangkas:** `W5a/W5b` dan `W6` tetap memicu `11–16/150` *flag*. `W1_conf_a05` menyisakan `2/150` *flag* (`2/10` `sid=4`). `W2a/W2b_conf_a03/a02` (`0/150`) menekan `Recall_min` ke `87.50%` dan menaikkan `weak5_rej` ke `30.13%`. `W4b_efloor_p95_w0` berbahaya untuk lesi lemah (`minLes/p95_va` terukur langsung `< 1.0×` pada `4/5` *fold* `cranial opp8/skip5` & `thorax opp8` serta `3/5` *fold* `thorax skip5`, `Recall_min 91.67%`).
- **Mengapa `W3a_wn_q95_max` menang terhadap 3 rival terdekat menurut 5 kriteria:**
  1. **Dampak tertinggi:** `0/150` *flag* eval (`3.52%`, maks `7.70%`), `0/150` *unseen* (`3.56%`, maks `8.25%`), `0/10` *locked* `sid=4` (maks `6.02%/6.88%`), `0/10` pada `spike_1ch_5x` (`5.40%`, maks `8.35%` vs `W0` `4/10`), dan `Spec` naik `93.51% → 95.90%` (`min 85.94%`).
  2. **Perbandingan adil vs rival dekat:**
     - **vs `W3c_wn_q95_only`:** `W3c` punya `Recall` sedikit lebih tinggi (`98.61%`, `min 93.75%`) dan `weak5_rej` lebih rendah (`20.40%`), **tetapi membuang jangkar `va_null`** sehingga `Spec` turun di bawah `95%` (`94.18%`, `min 81.25%`), margin terhadap `10%` tipis (maks `8.65%/8.80%`), rentan jika *null* nyata bergeser non-Gaussian, dan belum diuji di `stress_locked_sid4_summary`.
     - **vs `W3b_wn_q97_max`:** `W3b` memberi margin *flag* lebih tebal (maks `5.40%/6.10%`, `Spec 96.82%`), tetapi mengorbankan `Recall` (`98.23%`) dan menaikkan `weak5_rej` ke `24.53%` (`+1.07 pp` rata-rata; `+5 pp` pada `cranial skip5` `48% → 53%`, `+4 pp` pada `thorax opp8` `44% → 48%`). Karena `W3a` sudah `0/150` di bawah `10%` pada kuantil target `95%`, `W3a` lebih proporsional (`W3b` tetap opsi konservatif yang sah).
     - **vs `W4c_efloor_p05_w3a`:** Identik dengan `W3a` di seluruh metrik `1.0×`, `zero_rej_rate=100%`, dan seluruh uji stres (`0.00×–2.00×`, `spike`; selisih tunggal `wn_un_max` `0.0820` vs `0.0825`). Tambahan `+4 B` & `384` ops/frame tidak memberi manfaat terukur pada `B1_w15` (hanya relevan sebagai asuransi jika suatu saat dipakai pada model yang rawan bias `x=0`).
  3. **Efek samping & biaya minimal:** **`0 B`, `0 MACs`**, `Recall` rata-rata hanya turun `−0.30 pp` (`98.63% → 98.33%`, `min` tetap `92.71%`), `weak5_rej +3.73 pp` (`19.73% → 23.47%`), `small5_rej +1.60 pp` (`5.87% → 7.47%`), `ex_nl_detected 10/10`, dan `bal2`/`AUC2`/`S8`/`PE` tidak tersentuh.
  4. **Tanpa *overengineering*:** Cukup satu aturan `max(conformal_95(va_null), Q_0.95(wn_cal[n=500]))` dengan *seed* kalibrasi terpisah.
  5. **Tervalidasi simulasi:** Teruji pada `900` *fit* `LOOSV`, `20` *fit* *locked* `sid=4` (`n=5,000`), *seed* *unseen*, paritas `0.000000`, *equivariance* `<= 1.11e-16`, dan stres `0.00×–2.00×` + `spike_1ch_5x/10x`. Tidak ada celah tak teruji yang menuntut *sweep* tambahan saat ini.

---

## 5. Dampaknya

- **Hasil validasi ulang *post-apply* (`gate0_ring_b1_w15_w3a_post_apply_summary.json`):**
  - **Paritas *legacy* penuh:** Default `legacy` vs `gate0_post_fix_summary.json` **`max|Δ| = 0.000000`**, `b1_w15` + `th_policy="legacy"` vs `gate0_ring_b1_w15_post_apply_summary.json` **`max|Δ| = 0.000000`**, dan *batched* `int8_sim` vs helper `src/` **`0.0`**.
  - **Locked `sid=4` (`10` pasangan `ring_g2a`, *seed* `cal=55442`, `audit=9442`, `unseen=29442`):** **`bal2_i8 = 87.50%–100.00%` (`10/10`)**, `AUROC 98.40%–100.00%`, **`wnFPR` `0/10` *flag*** pada `n=2,000` (`0.85%–6.40%` eval; `0.75%–6.35%` *unseen*) maupun `n=5,000` (`0.98%–6.02%` eval; `0.86%–6.88%` *unseen*), sehingga **gabungan hijau OK = `10/10`** (`6` *binding* `conformal_95`, `4` *binding* `wn_cal_q95`).
  - **`150` *fit* `LOOSV` (`5-fold × 3 seed`):** **`bal2_i8 = 97.43%` (`min 89.84%`, tak berubah)**, `AUROC 99.52%`, `S8 81.38%` (`S8±1 96.97%`), `PE 18.53 mm`, **`wnFPR` `0/150` *flag*** (eval `3.52%`, maks `7.70%`; *unseen* `3.56%`, maks `8.25%`; `105` `conformal_95` / `45` `wn_cal_q95`), `Spec 95.90%` (`+2.39 pp` vs `W0`, `min 85.94%`), `Recall 98.33%` (`−0.30 pp`, `min 92.71%`), `weak5_rej 23.47%` (`+3.73 pp`), `small5_rej 7.47%` (`+1.60 pp`), `prob_zero_max 0.3832`, `zero_rej_rate 100%`, `max|i8−fp64| 2cls 0.2268` (`mean 0.0020`), dan *equivariance* presisi mesin (`bin 0.0`, `cls2 1.11e-16`, `s8 2.78e-17`, `xy 4.16e-17`).
- **Memori & komputasi (`ESTIMATED_INT8_BYTES`, belum termasuk SRAM aktivasi & *overhead* MCU):**
  - `C0_baseline`: `1,684 B` | `14,928` MACs.
  - `B1_w15` + `W3a_wn_q95_max`: **`1,716 B`** (`1,700 B` bobot + `16 B` *scaler* `fp32`; **`W3a` `+0 B`**) | **`14,944` MACs** (**`W3a` `+0` MACs**) + preprocessing `rho_perp` (`M=96`: `3,456–3,840` ops *real*/frame, `134.31 µs`; `M=192`: `6,912–7,680` ops *real*/frame, `140.52 µs`) | inferensi `int8_sim` `0.6364 ms/frame` & kalibrasi sekali `W3a` (`n=500`) `118.38 ms` (`DESKTOP_CPU_TIMING_ONLY`).
- **Keterbatasan yang wajib diingat:**
  1. **Sensitivitas `1.5×–2.0×` *noise*:** Bila *noise* melampaui *floor* kalibrasi, **semua** kebijakan ambang gagal — pada `wn_1.50x`, rata-rata FPR melonjak **`35.48%–59.75%`** (`W3a`: `53.02%`), dan pada `wn_2.00x` **`72.77%–85.44%`** (`W3a`: `82.60%`). Ambang wajib dikalibrasi ulang terhadap lantai *noise* perangkat nyata.
  2. **Kontrak fitur & *drift* temporal:** `B1_w15` memakai `DUAL_FD_PLUS_ALPHA_V2_RES` (4 array yang sama, namun bukan murni `ddv_fd_c`). Pada `SYNTHETIC_SENSITIVITY_CHECK` (`sid=4`, `opp_unique_d8`), **ketiga model** (`C0`, `A4c`, `B1`) sama-sama jatuh pada `temporal_afe_0.5pct` (`0.5000–0.7188`) dan `phase_quant_1deg` (`0.5000–0.8438`).
  3. **Perturbasi generator belum aktif:** Di `eidors_pipeline/generate_gate0_dual.py`, `afe_gain1/2` (baris `309–310`) dan `d_th`/`d_z` (baris `319–320`) dihitung tetapi belum diterapkan ke `V10`/`V100` (baris `405–409` hanya menerapkan `cm_scale = 1.0 + 0.002*(zl_s - 1.0)` + *white noise*).
  4. **Batas validasi fisik & ruang lingkup:** Data masih `SANDBOX_SINGLE_GEOMETRY`, mayoritas `MW-Born`, belum diuji di mikrokontroler fisik (`MCU_NOT_YET_TESTED`) maupun data klinis, dan `breast_planar` (`planar_4x4`) berada di luar cakupan perbaikan `ring_g2a` ini.

---

## 6. Langkah Selanjutnya yang Direkomendasikan

1. **Aktifkan perturbasi stres di generator** (`afe_gain1/2`, `d_th`, `d_z`, serta uji *drift* `temporal_afe` dan `phase_quant_1deg`) pada split uji terpisah sebelum klaim ketahanan hardware.
2. **Tinjau kontrak fitur `DUAL_FD_PLUS_ALPHA_V2_RES` & *merge* `exp/ring-2cls-ablation → main`** (termasuk merapikan catatan usang *imbalance* `1:3` di `eidors_pipeline/GATE0_DATASET_HANDOFF.md`).
3. **Kalibrasi ulang `wnFPR` & `energy_floor` di perangkat nyata** saat transisi ke pengukuran tangki/MCU (mengingat `wn_1.50x–2.00x` tetap menaikkan FPR tanpa estimasi *noise floor* aktual).

---

## 7. Lampiran Singkat

### Tabel A — Perbandingan `bal2_i8` (`5-fold LOOSV × 3 seed`, `150` *fit*)

| Konfigurasi | Rata-rata `bal2_i8` (`min`) | `thigh` (`o8 / s5`) | `forearm` (`o8 / s5`) | `thorax` (`o8 / s5`) | `wnFPR` eval flag | Biaya (`ESTIMATED_INT8_BYTES`) |
|---|---:|---:|---:|---:|---:|---|
| `C0_baseline` (murni `fdEIT`) | `85.93%` (`60.94%`) | `79.69% / 79.79%` | `70.42% / 69.37%` | `92.55% / 92.45%` | `19/150` | `1,684 B`, `14,928` MACs |
| `A4c_clip_w15` (murni `fdEIT`)* | `88.69%` (`63.28%`) | `80.83% / 81.67%` | `77.97% / 78.39%` | `93.96% / 95.57%` | `17/150`* | `1,684 B`, `14,928` MACs |
| `B1_clip_rho` (`w_2cls=0.6`) | `96.68%` (`85.16%`) | `98.02% / 99.06%` | `96.82% / 94.90%` | `93.33% / 92.97%` | `11/150` | `1,716 B`, `14,944` MACs + `rho_perp` |
| **`B1_w15` (opt-in `f9d4c9b`)** | **`97.43%` (`89.84%`)** | **`98.91% / 98.44%`** | **`97.03% / 96.88%`** | **`95.73% / 95.31%`** | **`10/150`** | **`1,716 B`, `14,944` MACs + `rho_perp`** |

*\*Angka `A4c_clip_w15` bersumber dari `ring_2cls_ablation_summary.json` (`n=100` sampel `wnFPR` per *fit*: `1+4+2+3+1+2+2+0+1+1 = 17/150`; pembanding `n=100` di berkas sama: `C0 20/150`, `B1 27/150`). Baris lain bersumber dari `ring_wnfpr_ablation_summary.json` (`n=2,000`).*

### Tabel B — Perbandingan Kebijakan `wnFPR` pada `B1_w15` (`150` *fit* `LOOSV`)

| Kebijakan | `wnFPR` ev (maks, flag) | `wnFPR` *unseen* (maks, flag) | `Spec` (`min`) | `Recall` (`min`) | `weak5_rej` | Biaya Ekstra | Status |
|---|---:|---:|---:|---:|---:|---|---|
| `W0_val_q95` (saat ini) | `5.73%` (`14.70%`, `10/150`) | `5.80%` (`15.10%`, `13/150`) | `93.51%` (`81.25%`) | `98.63%` (`92.71%`) | `19.73%` | `0 B / 0 MACs` | *Baseline* |
| `W1_conf_a05` | `3.99%` (`12.60%`, `2/150`) | `4.04%` (`11.55%`, `2/150`) | `95.29%` (`82.81%`) | `98.37%` (`92.71%`) | `22.93%` | `0 B / 0 MACs` | Sisa `2/10` `sid=4` |
| `W2a_conf_a03` | `1.24%` (`8.50%`, `0/150`) | `1.27%` (`8.15%`, `0/150`) | `98.44%` (`87.50%`) | `97.64%` (`87.50%`) | `30.13%` | `0 B / 0 MACs` | *Recall* turun |
| `W3c_wn_q95_only` | `5.25%` (`8.65%`, `0/150`) | `5.32%` (`8.80%`, `0/150`) | `94.18%` (`81.25%`) | `98.61%` (`93.75%`) | `20.40%` | `0 B / 0 MACs` | Tanpa `va_null` |
| **`W3a_wn_q95_max`** | **`3.52%` (`7.70%`, `0/150`)** | **`3.56%` (`8.25%`, `0/150`)** | **`95.90%` (`85.94%`)** | **`98.33%` (`92.71%`)** | **`23.47%`** | **`0 B / 0 MACs`** | **Diterapkan *opt-in*** |
| `W3b_wn_q97_max` | `2.70%` (`5.40%`, `0/150`) | `2.74%` (`6.10%`, `0/150`) | `96.82%` (`85.94%`) | `98.23%` (`92.71%`) | `24.53%` | `0 B / 0 MACs` | Opsi konservatif |
| `W4c_efloor_p05_w3a` | `3.52%` (`7.70%`, `0/150`) | `3.56%` (`8.20%`, `0/150`) | `95.90%` (`85.94%`) | `98.33%` (`92.71%`) | `23.47%` | `+4 B / 384 ops` | Asuransi `x=0` |
| `W4b_efloor_p95_w0` | `0.40%` (`1.50%`, `0/150`) | `0.39%` (`1.55%`, `0/150`) | `99.25%` (`95.31%`) | `98.33%` (`91.67%`) | `25.07%` | `+4 B / 384 ops` | Berisiko (`<1.0×`) |

*Sumber: `eidors_pipeline/demo_outputs/ring_2cls_ablation_summary.json`, `eidors_pipeline/demo_outputs/gate0_ring_b1_w15_post_apply_summary.json`, `eidors_pipeline/demo_outputs/ring_wnfpr_ablation_summary.json`, dan `eidors_pipeline/demo_outputs/gate0_ring_b1_w15_w3a_post_apply_summary.json`.*

### Status Repositori
- **Branch:** `exp/ring-2cls-ablation` (di atas `3d1dab3`, `main @ 774a54b`; commit implementasi `W3a_wn_q95_max` + `AUDIT.md` dilakukan setelah penyuntingan dokumen ini sehingga hash `HEAD` terbaru dicatat di `git log`). Belum di-*push* dan belum di-*merge* ke `main`.
- **Unit tests:** **`53/53 OK`** (`./.venv_eit/bin/python -m unittest discover -s tests -v`, `31.267s`).
