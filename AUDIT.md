# AUDIT: Diagnosis & Evaluasi Celah Akurasi 2-Class pada `ring_g2a`

> **Status Dokumen:** Audit cabang `exp/ring-2cls-ablation` (`HEAD` di `f9d4c9b`, belum di-*push* dan belum di-*merge* ke `main`), mencakup diagnosis `2-class` (`c0b530e`), implementasi *opt-in* preset **`B1_w15`** pada **`CircCNN_shared_H8`** (`f9d4c9b`), audit & perbaikan `doop` V3 (`610wt9Zo_p`), serta investigasi & re-validasi penuh **`wnFPR Flag`**.  
> **Batas Ruang Lingkup:** Seluruh hasil berasal dari simulasi lokal (`SANDBOX_SINGLE_GEOMETRY`, `NON_CLINICAL_PHANTOM`, `SIMULATED_INT8_EVAL`, `ESTIMATED_INT8_BYTES`, `DESKTOP_CPU_TIMING_ONLY`, `MCU_NOT_YET_TESTED`, `SYNTHETIC_SENSITIVITY_CHECK`).

---

## 1. Ringkasan Singkat (TL;DR)

Empat dari sepuluh eksperimen sensor sabuk `ring_g2a` (`thigh_ring` dan `forearm_ring` pada protokol `opp_unique_d8` maupun `skip5_d6`) gagal memenuhi target akurasi klasifikasi 2-kelas (`bal2` *balanced accuracy* — rata-rata akurasi kedua kelas agar tidak bias ke kelas mayoritas — dengan batas lulus `>= 0.85`). Audit membuktikan penyebab utamanya adalah keterbatasan fisik fitur *frequency-difference* (`ddv_fd_c`) yang kehilangan pembeda fase di jaringan `tissue_bg`, ditambah lonjakan bobot kalibrasi `|c_i|` pada `forearm_ring`. Dari dua opsi solusi yang lolos validasi ulang (`5-fold LOOSV × 3 seed`), **`A4c_clip_w15`** tetap murni `fdEIT` tanpa biaya memori tambahan tetapi belum menembus `0.85` pada `thigh` dan `forearm`, sedangkan **`B1_clip_rho`** mengangkat seluruh `10/10` pasangan `ring_g2a` ke rentang `0.93–1.00` dengan tambahan hanya `32 B` estimasi memori dan `16` MACs (plus preprocessing sinyal referensi `V_100k`). Keputusan yang perlu diambil sekarang adalah memilih salah satu opsi tersebut untuk masuk ke `src/`, sekaligus menyiapkan dataset uji stres nyata sebelum klaim kesiapan hardware.

---

## 2. Apa Masalahnya

Pada evaluasi *baseline* `gate0_post_fix_summary.json` (`main @ 774a54b`, `subject_id=4` sebagai data uji tak terlihat), model `SharedEquivCircCNN` (`H=8`) sangat baik dalam mendeteksi ada atau tidaknya anomali (`AUROC 0.9884–1.0000`). Namun, ketika harus membedakan **jenis anomali** (`2-class`: kelas `0` *resistive* vs kelas `1` *conductive*), hasilnya terbelah tajam:

- **Lulus target (`bal2 >= 0.85`):** `cranial_ring` (`1.0000 / 1.0000`), `thorax_ring` (`0.8750 / 0.8594`), dan `calf_ring` (`0.8828 / 0.9219`).
- **Di bawah target (`bal2 < 0.85`):**
  - `thigh_ring`: `0.7734` (`opp_unique_d8`) dan `0.7969` (`skip5_d6`)
  - `forearm_ring`: `0.7656` (`opp_unique_d8`) dan `0.7109` (`skip5_d6`)

**Mengapa ini penting?** Dalam alur monitoring EIT, sekadar tahu "ada kelainan" belum cukup. Salah membedakan lesi *resistive* (misalnya gumpalan beku) dari lesi *conductive* (misalnya perdarahan segar atau edema) langsung menurunkan nilai guna keputusan klinis maupun demo perangkat. Masalah ini juga perlu dipastikan bukan akibat *bug* kode sebelum kita menambah kompleksitas model.

---

## 3. Apa Root Cause-nya

### A. Penyebab Utama (*Primary Root Causes*)

1. **Ambiguitas fase `ddv_fd_c` pada latar jaringan `tissue_bg`:**
   - Pipeline *baseline* hanya memasukkan fitur selisih dua frekuensi yang sudah dikalibrasi (`ddv_fd_c`, yaitu sinyal `100 kHz` dikurangi sinyal `10 kHz` setelah faktor kalibrasi `c_i`).
   - Pada latar `tissue_bg` (`g2/g1 = 1.0056 - 0.0009j`), respons residual terlinierisasi untuk ketiga patologi ekstremitas sama-sama memiliki komponen imajiner positif: `hematoma_clotted` (`+82.1°`), `hematoma_fresh` (`+92.3°`), dan `soft_tissue_edema` (`+49.1°`).
   - Jarak fase antara `hematoma_clotted` (kelas `0`) dan `hematoma_fresh` (kelas `1`) hanya **`10.2°`**, sementara tanda perubahan statis (`±dV`) hilang akibat pengurangan antarfrekuensi. Akibatnya, baik pada `thigh_ring` maupun `forearm_ring`, informasi `ddv_fd_c` saja terlalu lemah untuk memisahkan kedua kelas secara stabil.
   - Sebagai pembanding, fitur rasio dispersi-terhadap-statis `rho_perp` (yang membandingkan `ddv_fd_c` dengan residual `V_100k` terhadap `V_ref_100k` setelah penyelarasan *alpha*, memakai 4 array yang sama) langsung memisahkan median fase kelas `0` vs kelas `1` sekitar **`148°–153°`** pada `thigh_ring` dan `forearm_ring`.

2. **Amplifikasi *zero-crossing* oleh nilai `|c_i|` ekstrem pada `forearm_ring`:**
   - Pada beberapa kanal pengukuran di `forearm_ring`, nilai pembagi kalibrasi membesar drastis (`max|c_i| = 2.114..3.918` pada `opp_unique_d8` dan `1.379..3.246` pada `skip5_d6`), jauh lebih besar dibandingkan `thigh_ring` (`1.015..1.025`).
   - Nilai `|c_i|` besar ini memperbesar *noise* dan menekan kontribusi kanal informatif, sehingga sinyal pembeda antar kelas di `forearm_ring` tergerus sebelum masuk ke jaringan saraf.

### B. Faktor Pendukung (*Secondary / Contributing Factors*)

- **Dominasi tugas arah (`s8`) pada *early stopping*:** Kriteria pemilihan titik henti terbaik (`best_val_loss`) menggabungkan beberapa *head* sekaligus. Akibatnya, pelatihan berhenti relatif cepat (rata-rata sekitar epoch `13–19` pada *baseline*) mengikuti penurunan loss lokasi, sebelum kepala `2-class` selesai konvergen optimal.
- **Bobot evaluasi `2-class` di *validation loss* tidak diseimbangkan:** Di `src/circ_cnn_shared.py:901`, `loss` validasi memakai `pos_weight_2cls=1.0` meskipun rasio kelas `0:1` tidak seimbang (`1:2` pada sebagian besar mode). Efeknya kecil dibanding dua akar masalah fisik di atas.

### C. Dugaan yang Terbukti **Bukan** Penyebab

- **Bukan *bug* `pos_weight_2cls` saat training:** Catatan lama di `eidors_pipeline/GATE0_DATASET_HANDOFF.md` yang menyebut training tanpa *class weighting* sudah usang. Kode aktual di `src/circ_cnn_shared.py:839-842` sudah menghitung `pos_wc = n_neg / n_pos` dan meneruskannya ke fungsi *loss* training pada baris `:876`.
- **Bukan salah urutan kanal (`rel_order`) atau salah ambang `>= 0.5`:** Keduanya sudah diperbaiki sebelumnya di `main @ 8e010af`.
- **Bukan *outlier* subjek `sid=4`:** Pola kegagalan `thigh_ring` dan `forearm_ring` muncul konsisten di seluruh `5-fold` subjek (`LOOSV`).
- **Bukan rusak karena kuantisasi `int8_sim`:** Rata-rata selisih absolut `bal2` antara `int8_sim` dan `fp64` hanya `0.0003–0.0056` pada *baseline* (`C0_baseline`).
- **Bukan duplikasi koordinat lintas subjek atau kebocoran data (*data leakage*):** Uji *shuffled-label* pada `thigh_ring` dan `forearm_ring` jatuh ke tingkat acak (`bal2` `0.32–0.56`, `AUC2` `0.29–0.58`), dan hasil tanpa duplikat (`nd_bal2`) hampir identik dengan skor utama (selisih `<= 0.007` pada *baseline*). Pada `cranial_ring`, skor acak sempat naik saat hanya label *train* yang diacak karena *val* tidak diacak dan data *cranial* mudah dipisahkan; pada uji tindak lanjut saat *train+val* sama-sama diacak, skor berayun bebas dua arah di sekitar acak.

---

## 4. Apa yang Sudah Dilakukan & Pilihan Solusinya

Eksperimen dilakukan lewat skrip terpisah `eidors_pipeline/exp_ring_2cls_ablation.py` tanpa mengubah `src/`, `configs/`, `*.npz`, maupun JSON *baseline*. Tahap awal menyaring beberapa ide kecil dan menolak ide yang tidak sepadan sebelum menjalankan validasi penuh pada tiga kandidat utama:

- **Dipangkas (*pruned* — efek kecil / kalah dari *noise floor*):** penyesuaian bobot `val_loss` saja, penyetelan ambang `2-class` di *validation set*, serta normalisasi di kepala `2-class` yang justru menjatuhkan performa secara tajam.
- **Ditolak (*rejected* — *overengineering*):** normalisasi unit pada *input* dan gabungan beberapa modifikasi berat yang menaikkan kompleksitas komputasi serta memperlebar *overfitting gap* tanpa sepadan dengan hasil.

Dua kandidat yang lolos disandingkan terhadap `C0_baseline` menggunakan **`5-fold` *subject-disjoint* LOOSV × `3` seed (`15` *fit* per pasangan)**:

### Opsi 1 — `A4c_clip_w15` (Konservatif, murni `fdEIT`)
- **Apa yang diubah:** Membatasi bobot kanal dengan `w_i = min(1.0, 1.2 / |c_i|)` sebelum proyeksi `P⊥`, dan menaikkan bobot loss `2-class` dari `0.6` ke `1.5`.
- **Syarat input:** Tetap murni fitur `ddv_fd_c` seperti *baseline*.
- **Kelebihan:** **Nol** tambahan memori bobot (`1,684 B`) dan **nol** tambahan MACs (`14,928`). Sangat membantu `forearm_ring` (`+7.55` hingga `+9.01 pp`), `thorax_ring skip5` (`+3.12 pp`, menang `15/15`), dan `calf_ring skip5` (`+2.92 pp`).
- **Kekurangan:** Tidak menyelesaikan ambiguitas fase di `tissue_bg`. Rata-rata `bal2` pada **`thigh_ring` (`0.8083 / 0.8167`)** dan **`forearm_ring` (`0.7797 / 0.7839`)** masih **di bawah target `0.85`**. Selain itu, *generalization gap* (`train → test`) pada `forearm_ring` sedikit melebar (`+0.097..+0.108`).

### Opsi 2 — `B1_clip_rho` (Rekomendasi Performa, `fdEIT` + `rho_perp`)
- **Apa yang diubah:** Tetap memakai *clipping* `w_i = min(1.0, 1.2 / |c_i|)` dan `w_2cls = 0.6`, lalu menambahkan 2 fitur skalar `[Re(rho_perp), Im(rho_perp)]` **hanya ke kepala `2-class`**.
- **Syarat input:** Memakai **4 array inferensi yang persis sama** dengan *baseline* (`V_10k`, `V_100k`, `V_ref_10k`, `V_ref_100k`), tetapi secara kontrak fisika masuk kategori `DUAL_FD_PLUS_ALPHA_V2_RES` (bukan lagi murni `ddv_fd_c` tunggal).
- **Kelebihan:** Melompatkan seluruh **`10/10` pasangan `ring_g2a`** jauh di atas target `0.85` (rentang rata-rata `0.9297–1.0000`). Lompatan terbesar terjadi tepat di dua mode yang tadinya gagal: `thigh_ring` (`+18.33` / `+19.27 pp`) dan `forearm_ring` (`+26.41` / `+25.52 pp`), masing-masing menang **`15/15`** *fit*. *Generalization gap* juga justru mengecil drastis (`-0.0009` hingga `+0.0394`).
- **Kekurangan:** Ada sedikit biaya tambahan estimasi memori (`+32 B` total: `16 B` bobot + `16 B` *scaler* `fp32`), `+16` MACs pada jaringan, serta perhitungan vektor `rho_perp` saat preprocessing (**koreksi audit lanjutan:** `3,456–3,840` operasi *real*/frame untuk `M=96` dan `6,912–7,680` untuk `M=192`; bukan 6 juta — teks lama `"~6M"` merujuk ke `6 × M` kanal). Pada satu *fit* ekstrem `forearm_ring opp_unique_d8`, selisih tunggal `int8_sim` vs `fp64` sempat mencapai `0.2864` (meski rata-ratanya tetap sangat kecil, `0.0052`).

---

## 5. Dampaknya

- **Prediksi & stabilitas:** Reproduksi `C0_baseline` cocok dengan `gate0_post_fix_summary.json` (`max|Δbal2_i8| = 0.000038`), dan uji *cyclic-shift equivariance* seluruh kandidat tetap presisi mesin (`<= 1.55e-15`; jalur deteksi biner `B1` identik `0.0` dengan *baseline*). Perlu dicatat bahwa peringatan uji *white-noise* (`wnFPR`, `n=100` sampel per *fit*) tetap muncul pada sebagian kecil *fit* di ketiga model (`C0`: `1–6/15`, `A4c`: `0–4/15`, `B1`: `0–6/15`, `wn_fpr_max` `0.10–0.29`), sehingga masalah itu independen dari `rho_perp` dan tetap perlu diawasi saat pelatihan final.
- **Memori & komputasi (`ESTIMATED_INT8_BYTES`, belum termasuk *buffer* SRAM aktivasi & *overhead* MCU):**
  - `C0_baseline` dan `A4c_clip_w15`: `1,684 B` | `14,928` MACs | `~0.91 ms/frame` (`DESKTOP_CPU_TIMING_ONLY`).
  - `B1_clip_rho`: `1,716 B` total (`1,700 B` bobot + `16 B` *scaler*) | `14,944` MACs + preprocessing `rho_perp` | `~0.91 ms/frame` (`DESKTOP_CPU_TIMING_ONLY`).
- **Keterbatasan yang masih terbuka (wajib diingat):**
  1. **Uji stres generator belum aktif:** Di `eidors_pipeline/generate_gate0_dual.py`, variabel `afe_gain1/2` serta pergeseran sabuk (`d_th`, `d_z`) memang dihitung tetapi **belum diterapkan** ke tegangan keluar — saat ini hanya `cm_scale` kecil (`1 + 0.002*(zl_s - 1)`) dan *white noise* `72 dB` yang aktif.
  2. **Kerentanan terhadap *drift* temporal & kuantisasi fase:** Pada `SYNTHETIC_SENSITIVITY_CHECK` (`sid=4`, `opp_unique_d8`), `B1_clip_rho` tetap kuat menghadapi *mismatch* `cm_2pct_5deg`, `shared_ch_gain_2.0pct`, dan `60 dB` (pada `thigh`/`forearm`). Namun **ketiga model** (`C0`, `A4c`, `B1`) sama-sama jatuh tajam saat terkena `temporal_afe_0.5pct` (`0.5000–0.7188`) dan `phase_quant_1deg` (`0.5000–0.8438`).
  3. **Batas validasi fisik:** Dataset masih `SANDBOX_SINGLE_GEOMETRY` (1 anatomi dasar per organ), mayoritas `MW-Born`, dan belum diuji di mikrokontroler fisik maupun data klinis.

### Langkah Selanjutnya yang Direkomendasikan
1. **Putuskan kontrak fitur di `src/`:** Jika tim menyetujui penggunaan `V_100k` *alpha-aligned residual* (`DUAL_FD_PLUS_ALPHA_V2_RES`), terapkan **`B1_clip_rho`** secara *opt-in* (default lama tetap tidak berubah agar kompatibel mundur). Jika tim mewajibkan fitur murni `ddv_fd_c`, gunakan **`A4c_clip_w15`** dengan catatan jujur bahwa `thigh_ring` dan `forearm_ring` belum mencapai `0.85`.
2. **Perkuat dataset `test_stress` (prioritas paralel):** Aktifkan injeksi pergeseran sabuk (`d_th`, `d_z`), variasi `z_l` per elektrode, serta *drift* `temporal_afe` dan kuantisasi fase pada split uji terpisah agar klaim ketahanan lebih realistis sebelum tahap hardware/MCU.
3. **Rapikan dokumentasi lama:** Perbarui catatan usang soal *"bug imbalance 1:3"* di `eidors_pipeline/GATE0_DATASET_HANDOFF.md` saat izin edit dokumentasi diberikan.

---

## 6. Lampiran Singkat

### Ringkasan `5-fold LOOSV × 3 seed` (`bal2_i8` mean ± std)

| Mode & Protokol | `C0_baseline` | `A4c_clip_w15` | `B1_clip_rho` | `Δ B1 vs C0` | Menang (`B1`) |
|---|---:|---:|---:|---:|---:|
| `cranial_ring` · `opp_unique_d8` | `1.0000 ± 0.0000` | `1.0000 ± 0.0000` | `0.9995 ± 0.0017` | `-0.0005` | `0/15` (`14` seri) |
| `cranial_ring` · `skip5_d6` | `0.9917 ± 0.0148` | `0.9963 ± 0.0071` | `1.0000 ± 0.0000` | `+0.0083` | `4/15` (`11` seri) |
| `thorax_ring` · `opp_unique_d8` | `0.9255 ± 0.0287` | `0.9396 ± 0.0254` | `0.9333 ± 0.0288` | `+0.0078` | `10/15` |
| `thorax_ring` · `skip5_d6` | `0.9245 ± 0.0253` | `0.9557 ± 0.0195` | `0.9297 ± 0.0298` | `+0.0052` | `8/15` |
| `calf_ring` · `opp_unique_d8` | `0.8849 ± 0.0320` | `0.8859 ± 0.0269` | `0.9693 ± 0.0190` | `+0.0844` | `15/15` |
| `calf_ring` · `skip5_d6` | `0.8740 ± 0.0329` | `0.9031 ± 0.0347` | `0.9479 ± 0.0342` | `+0.0740` | `15/15` |
| `thigh_ring` · `opp_unique_d8` | `0.7969 ± 0.0361` | `0.8083 ± 0.0308` | `0.9802 ± 0.0266` | `+0.1833` | `15/15` |
| `thigh_ring` · `skip5_d6` | `0.7979 ± 0.0333` | `0.8167 ± 0.0420` | `0.9906 ± 0.0107` | `+0.1927` | `15/15` |
| `forearm_ring` · `opp_unique_d8` | `0.7042 ± 0.0510` | `0.7797 ± 0.0618` | `0.9682 ± 0.0167` | `+0.2641` | `15/15` |
| `forearm_ring` · `skip5_d6` | `0.6937 ± 0.0381` | `0.7839 ± 0.0647` | `0.9490 ± 0.0360` | `+0.2552` | `15/15` |

*Sumber:* `eidors_pipeline/demo_outputs/ring_2cls_ablation_summary.json` (`total_wall_s = 798.8s`, `DESKTOP_CPU_TIMING_ONLY`).

### Status Repositori & Verifikasi (Snapshot Saat Ini)
- **Branch aktif:** `exp/ring-2cls-ablation` (`HEAD` di `f9d4c9b`, 2 commit di atas `main @ 774a54b`, belum di-*push* dan belum di-*merge* ke `main`).
- **Commit terbaru (`git log -n 6 --oneline`):**
  - `f9d4c9b` `feat(ring-2cls): add opt-in ci_clip_abs and rho_perp side-channel (B1_w15 validated)`
  - `c0b530e` `exp(ring-2cls): validate clip_fd+w2cls and rho_perp across 10 ring_g2a pairs`
  - `774a54b` `chore(gate0): record post-fix 18-run TinyML benchmark summary` (`origin/main`, `main`)
  - `8e010af` `merge: integrate fix/gate0-alignment (rel_order, 2cls >=0.5, planar prob calibration & FPR audit)`
  - `09a6aa0` `fix(gate0): use sigmoid probs for planar null calibration and 2cls eval`
  - `04a62e8` `fix(gate0): align ring rel_order, fix 2cls >=0.5 threshold, wire planar FPR audit`
- **Unit tests:** `50/50 OK` (`./.venv_eit/bin/python -m unittest discover -s tests -v`, `17.892s`).
- **Catatan status:** `src/`, `configs/`, `*.npz`, JSON *baseline*, dan `.gitignore` lokal tidak diubah oleh eksperimen `wnFPR` (eksperimen tersimpan terpisah di `eidors_pipeline/exp_ring_wnfpr_ablation.py` dan `eidors_pipeline/demo_outputs/ring_wnfpr_ablation_summary.json`).

---

## 7. Addendum: Validasi Lanjutan & Implementasi Opt-In Preset `B1_w15` (`f9d4c9b`)

> **Klarifikasi Penamaan:** **`B1_w15`** adalah **preset konfigurasi *opt-in*** (`ci_clip_abs=1.2`, `use_rho_perp=True`, `rho_clip=5.0`, `w_2cls=1.5`, `extra_2cls_dim=2`) pada model **`CircCNN_shared_H8`** (`SharedEquivCircCNN`), **bukan** model atau arsitektur baru.

Validasi tambahan pada `exp/ring-2cls-ablation` sebelum mengubah `src/` menemukan perbaikan kecil yang **mengungguli `B1_clip_rho` tanpa menambah 1 byte memori maupun 1 MAC**:

- **Alternatif minimal pemenang — preset `B1_w15` (`clip_abs=1.2`, `rho_perp`, `w_2cls=1.5`):** Mengganti `w_2cls` dari `0.6` ke `1.5` menutup penuh ketertinggalan `thorax_ring` terhadap `A4c_clip_w15` (`opp8`: `0.9333 → 0.9573`, `+2.40 pp`; `skip5`: `0.9297 → 0.9531`, `+2.34 pp`), sekaligus menaikkan `forearm_ring skip5` (`0.9490 → 0.9688`, `+1.98 pp`, `flg2k: 4/15 → 0/15`) dan `thigh_ring opp8` (`0.9802 → 0.9891`).
- **Clipping `|c_i| <= 1.2` terbukti wajib di `forearm_ring`:** Tanpa *clipping* (`B0_unclip_rho`), `forearm_ring` turun `−2.18 pp` (`opp8`) dan `−1.10 pp` (`skip5`); di organ lain (`max|c_i| <= 1.2`), identik bit-demi-bit.
- **Akar selisih `0.2864` `int8_sim` vs `fp64` (`forearm_ring opp8`, `fold=4, seed=43`, sampel `54`):** Aktivasi *trunk* `max|pool|=34.76` (outlier `|R*scale|=92.97` vs `p95=25.20`) menekan fitur `ex=[0.38, 0.46]` saat kuantisasi bersama `Wc1` (`ex_q=[1, 2]`). *Split-scale* memperbaiki `opp8` (`0.2864 → 0.1848`) tetapi memperburuk `skip5` (`0.0743 → 0.1390`), sehingga kuantisasi standar tetap dipertahankan.
- **Audit `wnFPR` dengan `n=2,000` (vs `n=100`):** Mayoritas *flag* tipis berasal dari variansi sampel kecil; hanya `thorax_ring skip5_d6` yang konsisten memiliki ekor lebih tinggi di **semua** model (`C0`: `0.082 / max 0.157`, `B1_w15`: `0.076 / max 0.152`, `B1_clip_rho`: `0.086 / max 0.260`).
- **Biaya preprocessing `rho_perp` terverifikasi:** `M=96` = `3,840` ops *real* (`3,456` dengan referensi terprakomputasi, `134.31 µs/frame` `DESKTOP_CPU_TIMING_ONLY`); `M=192` = `7,680` ops *real* (`6,912` terprakomputasi, `140.52 µs/frame`).
- **Implementasi *opt-in* di `src/` (commit `f9d4c9b`, paritas *legacy* tepat `0.000000`):**
  - `src/features.py`: `compute_rho_perp_2d(...)` (memakai ulang `calibrate_ci_complex` & `align_alpha_complex`).
  - `src/circ_cnn_shared.py`: `extra_2cls_dim: int = 0` pada `SharedEquivCircCNN` (default `0` tidak berubah; saat `2`, `Wc1` menjadi `(18, 8)`, `1,700 B` bobot + `16 B` *scaler* `fp32` = `1,716 B` `ESTIMATED_INT8_BYTES`, `14,944` MACs).
  - `src/multimode_pipeline.py`: `ci_clip_abs=None`, `use_rho_perp=False`, `rho_clip=5.0`, plus `compute_dataset_rho_perp_2d`.
  - `eidors_pipeline/run_gate0_dual_eval.py`: flag CLI `--ring-mode {legacy,b1_clip_rho,b1_w15}`, `--ring-only`, `--wn-samples`, `--out-json`, `--no-overlay`.
  - Unit tests: **`50/50 OK`** (`+3` tes baru di `tests/test_circ_cnn_shared.py` & `tests/test_multimode_pipeline.py`).
- **Hasil post-apply (`eidors_pipeline/demo_outputs/gate0_ring_b1_w15_post_apply_summary.json`):**
  - Locked `sid=4`, `seed=42`: **`10/10` `ring_g2a` lulus `bal2 >= 85%`** (`87.50%–100.00%`), namun **hanya `8/10` yang lolos `bal2 >= 85%` sekaligus `wnFPR(2k) <= 10%`** (`11/18` total hijau `OK` jika digabung `planar_4x4` `3/8`). Dua *flag* tipis `wnFPR(2k)`: `cranial skip5 12.25%` & `thigh skip5 10.75%`.
  - `5-fold LOOSV × 3 seed` (`150` *fit*): **`150/150` *fit* >= `89.84%`** (`cranial 1.0000/1.0000`, `thorax 0.9573/0.9531`, `calf 0.9672/0.9531`, `thigh 0.9891/0.9844`, `forearm 0.9703/0.9688`), dengan **`13/150` *fit* (`8.67%`)** terkena *flag* `wnFPR(2k)`.

---

## 8. Audit & Perbaikan Terverifikasi Laporan `doop` V3 (`610wt9Zo_p`)

Seluruh 5 *frame* kanvas `doop` V3 (`QUICK-EIT — Ringkasan TinyML Gate 0 (V3)`) diperiksa langsung melalui HTML *live* dan screenshot `get_frame_screenshot`, lalu dibandingkan terhadap JSON lokal. **Hanya klaim yang terbukti benar-benar bermasalah yang diedit;** artefak ekstraksi PDF/OCR dibiarkan.

| Klaim | Vonis | Bukti Utama (`live` + JSON) | Tindakan |
|---|---|---|---|
| 1. Penamaan `B1_w15` | `CONFIRMED_ISSUE` | Kanvas lama tidak menyebut `CircCNN_shared_H8` dan `Frame 04` menulis `"Semua 3 Arsitektur: ring B1 + P1 + P2"`. JSON mencatat `"model": "CircCNN_shared_H8"`, `"ring_mode": "b1_w15"`. | **FIXED** (`01–05` diperjelas sebagai preset *opt-in* pada `CircCNN_shared_H8`; `Frame 04` → `"3 Konfigurasi Model"`). |
| 2. Hitungan lulus vs legenda hijau | `PARTIALLY_TRUE` | `10/10` & `16/18` valid untuk `bal2 >= 85%` saja, namun legenda hijau `Frame 01` mensyaratkan **`bal2 >= 85%` DAN `wnFPR <= 10%`** (`8/10` ring, `3/8` planar, `11/18` total). Pill `wnFPR` Tabel B juga merah (`p-bad`) padahal sekelas dengan Tabel A (kuning `p-warn`). | **FIXED** (`Frame 01/04` kini memisahkan `bal2` vs hijau `OK` `8/10` / `11/18`; Tabel B diselaraskan ke `p-warn`). |
| 3. Ukuran sampel `wnFPR` & `LOOSV` flag | `PARTIALLY_TRUE` | `Frame 02` sudah memuat `n=2,000` vs `n=100`, tetapi header Tabel B `Frame 05` belum menulis `(n=100)` dan total `13/150` `LOOSV` *flag* belum tercantum di kanvas. | **FIXED** (Tabel B → `wnFPR (n=100)`; `13/150` `LOOSV` ditambahkan di `Frame 01/02/05`). |
| 4. Pergeseran metrik non-`bal2` vs `C0` | `PARTIALLY_TRUE` | Lonjakan `sid=4` (`thorax PE +8.98 mm`, `thigh s5 Spec −9.38 pp`) adalah variansi 1 *split* (`LOOSV` rata-rata `B1_w15−C0`: `ΔS8 +0.41 pp`, `ΔPE −0.39 mm`, `ΔSpec +0.10 pp`), namun `max|i8−fp64|` *2-class* naik di `thigh`/`forearm` (`0.141–0.227`, walau `mean` turun ke `0.0002–0.0040`). | **FIXED** (catatan ringkas 1 baris ditambahkan di footer `Frame 03`). |
| 5. Istilah & render visual (`PE_uv / PE_z`, `P⊥`, fase, `calf`) | `PARTIALLY_TRUE` | Simbol `PE_uv / PE_z`, `P⊥`, tanda fase, dan angka `calf_ring LOOSV` (`96.7 ± 2.1%` / `95.3 ± 2.2%`) **tampil bersih** (`FALSE_OR_OCR_ARTIFACT` / cocok JSON). Namun istilah `LOOSV`, `fit`, `sid=4`, `dual-mode`, `P⊥`, `ops real`, `energy_floor`, `temporal_afe`, `phase_quant_1deg` belum dijelaskan. | **Visual visual: SKIPPED** (sudah bersih). **Istilah teknis: FIXED** (glosarium ringkas di `Frame 02/04/05`). |

---

## 9. Investigasi, Komparasi Solusi & Re-Validasi `wnFPR Flag` (`ring_g2a`, Fokus Aktif)

Eksperimen mandiri tanpa menyentuh `src/` (`eidors_pipeline/exp_ring_wnfpr_ablation.py`, hasil di `eidors_pipeline/demo_outputs/ring_wnfpr_ablation_summary.json`, **`900` *fit* `LOOSV` + `20` *fit* locked `sid=4`**, paritas eksak `max_abs_delta = 0.000000` vs `gate0_ring_b1_w15_post_apply_summary.json`, paritas batch `int8_sim` `0.00e+00`, `total_wall_s = 1,587.64 s` `DESKTOP_CPU_TIMING_ONLY`):

### A. Akar Masalah (*Root Cause*)
- **Penyebab utama (`CONFIRMED_ROOT_CAUSE`):** Kalibrasi ambang **`np.quantile(va_null, 0.95)` pada sampel kecil `n_va_null = 64` (1 subjek validasi)** memiliki distribusi *exceedance* **`Beta(4.15, 60.85)`** dengan rata-rata teoritis **`6.38% ± 3.01%`** dan peluang melampaui `10%` sebesar **`12.04%`**. Itulah sebabnya `10–19/150` *fit* memicu `wnFPR > 10%` dengan korelasi kuat terhadap `FPR` data uji nyata (`r = +0.71..+0.76`) maupun *seed* *white-noise* tak terlihat (`r = +0.96..+0.98`, `mean|Δ| = 0.0057–0.0066`).
- **Terbukti BUKAN penyebab (`RULED_OUT`):**
  - **Bukan akibat preset `B1_w15`:** Pada `150` *fit* `LOOSV` dengan *seed* identik, **`C0_baseline` justru memicu lebih banyak *flag* (`19/150`, max `16.45%`)** dibanding `B1_w15` (`10/150` eval, `13/150` *unseen*, max `14.70%`).
  - **Bukan bias *inverted low-norm* (`af0f01a`)**: `prob_zero_max = 0.383 < 0.50`, korelasi `logit` vs *norm* positif (`+0.10..+0.18`), dan FPR pada `0.00×–0.50×` *noise* = **`0.00%`** di seluruh `10/10` pasangan.
  - **Bukan `preprocess_fn=None` atau kuantisasi `int8_sim`:** Selisih `wn_pp` vs `wn_raw` hanya `0.0009` (`r = 0.937`), dan `int8_sim` vs `fp64` identik pada rata-rata `5.73%`.
- **Faktor sekunder / batas lingkup:** `fit_train_null_pperp(max_rank=12)` menangkap `41.8%` energi *noise* `m_tr` vs `20.8%` di `m_va` (efek kecil `~0.1–0.3 pp`; **jangan hapus `P⊥`** karena krusial pada *drift* nyata). Selain itu, **semua** kebijakan ambang masih sensitif bila *noise* naik ke **`1.5×–2.0×`** (`50–85%` FPR), sehingga ambang harus dikalibrasi ulang terhadap lantai *noise* perangkat nyata.

### B. Ringkasan Kandidat & Rekomendasi (`B1_w15`, `150` *fit* `LOOSV`)

| Kebijakan | `wnFPR` eval (max, flag) | `wnFPR` *unseen* (max, flag) | `Recall` (min) | `Spec` | `weak5_rej` | Vonis |
|---|---:|---:|---:|---:|---:|---|
| `W0_val_q95` (saat ini) | `5.73%` (`14.70%`, `10/150`) | `5.80%` (`15.10%`, `13/150`) | `98.63%` (`92.71%`) | `93.51%` | `19.73%` | *Baseline* |
| `W1_conf_a05` (`conformal_95`) | `3.99%` (`12.60%`, `2/150`) | `4.04%` (`11.55%`, `2/150`) | `98.37%` (`92.71%`) | `95.29%` | `22.93%` | `OPTIONAL` (sisa `2/10` `sid=4`) |
| `W2a_conf_a03` (`k=63/64`) | `1.24%` (`8.50%`, `0/150`) | `1.27%` (`8.15%`, `0/150`) | `97.64%` (`87.50%`) | `98.44%` | `30.13%` | `OPTIONAL` (*Recall* turun lebih dalam) |
| **`W3a_wn_q95_max`** | **`3.52%` (`7.70%`, `0/150`)** | **`3.56%` (`8.25%`, `0/150`)** | **`98.33%` (`92.71%`)** | **`95.90%`** | **`23.47%`** | **`RECOMMEND`** (`0 B`, `0 MACs`) |
| **`W3b_wn_q97_max`** | **`2.70%` (`5.40%`, `0/150`)** | **`2.74%` (`6.10%`, `0/150`)** | **`98.23%` (`92.71%`)** | **`96.82%`** | **`24.53%`** | **`OPTIONAL_CONSERVATIVE`** (`0 B`, `0 MACs`) |
| `W4c_efloor_p05_w3a` | `3.52%` (`7.70%`, `0/150`) | `3.56%` (`8.20%`, `0/150`) | `98.33%` (`92.71%`) | `95.90%` | `23.47%` | **`RECOMMEND` (jika butuh penjaga `x=0`, `+4 B` / `384` ops)** |
| `W4b_efloor_p95_w0` | `0.40%` (`1.50%`, `0/150`) | `0.39%` (`1.55%`, `0/150`) | `98.33%` (`91.67%`) | `99.25%` | `25.07%` | `CAUTION` (`minLes/p95 = 0.982–0.988×` di `cranial`/`thorax`!) |
| `W5a/W5b` (`P⊥ r=4/0`) & `W6` (`wn_aug`) | `5.45–5.60%` (`11–16/150`) | `5.36–5.66%` (`11–12/150`) | `98.64–98.65%` | `93.66–94.00%` | — | `PRUNED_LOW_IMPACT` |

- **Langkah rekomendasi minimal berikutnya (menunggu persetujuan sebelum edit `src/`):** Ganti pemilihan ambang `np.quantile(va_null, 0.95)` di `eidors_pipeline/run_gate0_dual_eval.py` (dan opsional *helper* di `src/multimode_pipeline.py`) menjadi **`W3a_wn_q95_max`** = `max(conformal_95(va_null), Q_0.95(wn_cal[n=500]))` dengan *seed* kalibrasi terpisah dari *seed* evaluasi — plus opsional penjaga *dead-sensor* `efloor_p05` (`W4c`, `+4 B`, `3.33 µs/frame` CPU). Seluruh metrik `bal2` (`97.43%`), `AUC2`, `S8`, `PE`, *equivariance* (`<= 1.11e-16`), serta ukuran model (`1,716 B` `ESTIMATED_INT8_BYTES`) tetap tidak berubah.
