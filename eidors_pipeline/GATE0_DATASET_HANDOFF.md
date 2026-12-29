# GATE 0 — Real-Anatomy Dual-Interface EIT Dataset Spec & ML Handoff

> **Status dokumen:** `ACTIVE — DATASET FOCUS ONLY` *(2026-12-29)*
> **Tujuan:** Menjadi kontrak tunggal yang **ketat (*strict*)** antara tim **Dataset / Physics (Gate 0)** dan tim **ML / TinyML / Deep Learning (Lapis 1–3)** agar rekan tim dapat langsung melanjutkan pengembangan ML tanpa kebingungan skema, tanpa *data leakage*, dan tanpa salah mengklaim angka dielektrik.
> **Boundary:** Dokumen ini **membekukan fokus saat ini pada kelengkapan & validitas dataset Gate 0**. Eksperimen/tuning model TinyML diserahkan ke tim ML mengikuti **Step 1–5** di Bagian 6.

---

## 0. Ringkasan Eksekutif: Apa yang Sudah Dilakukan & Log Pergeseran Fokus

### 0.1 Kronologi Pergeseran Fokus (*Why We Shifted*)
| Tahap | Fokus Sebelumnya → Baru | Alasan Perubahan | Status |
|---|---|---|---|
| **1. Baseline `main @ f467f91`** | Audit mikro 2D/3D (`eit_audit/`, `2` mode: `cranial` `3888381` + `extremity` proxy silinder) | Sudah sangat matang (35/35 test, 4 real tank validated, AFE `#4B` GO), tapi belum ada pabrik data 3D multi-area yang seragam | **FROZEN (baca-saja)** |
| **2. Reset Multi-Area (Opsi B)** | `2` mode buatan → **`4` mode / `6` anatomi 3D asli** (`cranial`, `thorax`, `breast`, `calf`, `thigh`, `forearm`) | Supaya demo *in silico* jelas secara visual, bukan elips/silinder sintetis | **DONE (`6/6` aset asli)** |
| **3. Upgrade Visual & Resolusi** | Grid kasar (`37–74 px`, `imshow`) → **HR (`159–221 px`)** + **6 dashboard 3D Glass-Mesh MATLAB** | Grid awal terlalu kotak-kotak; visual kelas publikasi harus langsung pakai mesh segitiga asli + medan potensial real | **DONE (`6/6` PNG)** |
| **4. Dual-Interface Sensor** | Sabuk sirkular `ring_g2a` saja → **`ring_g2a` + *Patch* Planar `4×4` (`planar_4x4`)** | Menyelaraskan dengan desain modular 1 AFE di KTI Bab III (sabuk untuk penetrasi dalam; *patch* untuk `breast` & superfisial) | **DONE (`9/9` solve, `recip ≤ 2.6e-09`)** |
| **5. Grounding Dielektrik** | Nilai proxy umum → **`IT'IS V5.0` (Zenodo `21376087`)** + literatur *peer-reviewed* (`configs/dielectric_multimode.json`) | Agar sifat listrik spesimen/lesi (`10/100 kHz`) berbasis database ilmiah, bukan angka karangan | **DONE (tag jujur)** |
| **6. Batas Fokus Saat Ini ★** | Hentikan tuning TinyML → **Fokus 100% menyelesaikan & memvalidasi Dataset Gate 0** | Pembagian kerja tim yang bersih: **kita kunci dataset + skema ketat**, **rekan tim lanjut ML / TinyML / DL** | **ACTIVE** |

### 0.2 Yang Sudah Dikerjakan Hari Ini (2026-12-29)
1. **Doop Design MCP aktif** → canvas `c557TsSoAt` diperbarui dari `5` → `9` halaman & di-export ke [`EIT_Project_Progress_Roadmap.pdf`](../EIT_Project_Progress_Roadmap.pdf).
2. **Environment Windows siap:** `MATLAB R2025a` (`-nojvm -nosplash -batch`) + **EIDORS v3.12** + **Netgen 5.3** (`EIDORS_REAL_ANATOMY_SMOKE_ALL_PASS`), plus `Python 3.14` + `pyeit==1.2.4` + `shapely`.
3. **Bug EIDORS diperbaiki:** `build_models_3d.m` `mk_stim_patterns('{op}','{ad}')` dipotong ke `stim(1:8)` + `meas_sel(1:(8*16))` agar benar-benar **`96 ch` (`opp_unique_d8`)**, bukan `192 ch`.
4. **Seluruh aset 3D asli diunduh & MD5-verified** di `eidors_pipeline/raw_external/` (gitignored): `SAH262.mat`, `Torso 11047831` (`msh.zip` + `stl.zip`), `PHENOMENO Breast 5887359`, `BodyParts3D` STLs (kulit tubuh + kaki + tulang + otot betis/paha/lengan), dan `IT'IS V5.0` (`21376087`).
5. **Kode inti diperluas (*backward-compatible*):** `src/fvm3d_cem.py` (`build_planar_patch_4x4_electrodes`, `collect_all_exposed_faces`), `src/dataset_schema.py` (`sensor_type`, `el_xyz_mm`, `label_2cls`, `pathology_id`, `sub_anatomy`), `tests/test_planar_patch_4x4.py` (`6/6 OK` bersama `test_multimode_pipeline.py`).
6. **Dataset pertama lulus penuh:** `cranial_ring` (`800` sampel, `5` subjek *disjoint*, **`MW-vs-NL cos = 0.99999, rel = 0.0076`**).
7. **Seluruh 9/9 pasang dataset Gate 0 SELESAI & terverifikasi:** **`18` file `.npz` (`62.34 MB`)**, `7,200` sampel unik × `2` protokol (`opp_unique_d8` & `skip5_d6`), semua lulus `load_gate0_dataset()` + `split_disjoint_subjects()` (`0` NaN/Inf, `0` leakage), tersimpan bersama [`gate0_manifest_full.json`](data/gate0_dual/gate0_manifest_full.json).

### 0.3 Yang Sengaja TIDAK Dilanjutkan di Sesi Ini (Diserahkan ke Tim ML)
- **Tuning / training penuh `CircCNN_shared_H8` dan `TinyPlanarMLP`** (sudah ada starter & 1 smoke check `cranial_ring` sebagai bukti format siap dipakai).
- **Perbaikan `pos_weight_2cls` di `SharedEquivCircCNN.fit()`** (ditandai jelas di Step 3 agar `2cls` `cranial` tidak `0.500` akibat imbalance `1:3`).
- **UI demo pilih-mode** & **export C header `.h` ke ESP32-S3 / STM32H723** (Step 5, setelah model TinyML lulus Exit Gate 3).
- **Validasi dataset pengukuran EIT nyata (`Validasi B`)** — tetap dipisah di akhir (bukan dicampur ke data latih sintetis).

---

## 1. Snapshot Progres Gate 0 (Per 2026-12-29)

### 1.1 Komponen yang Sudah Selesai & Terverifikasi
- **Aset Anatomi 3D Asli (6/6 — Zero Synthetic Cylinders/Ellipsoids):**
  - `cranial`: `C:\Users\LENOVO\Documents\MATLAB\SAH262.mat` (`48,394` vtx, `262,368` tets, 4 kompartemen: `skull`, `brain`, `scalp`, `CSF`).
  - `thorax`: Zenodo **`11047831`** (`Torso with organs.msh`, `6,373,575` tets di `z=[1130..1360] mm` + organ STLs `Skin torso`, `Lung left/right`, `Heart shell`, `Trachea`, `Aorta`, `Blood`). MD5 ZIP terverifikasi (`msh.zip` `3cda5acde69cc447251f5802be1c0f0f`, `stl.zip` `40e07a50e4c9935e0326921822a6287b`).
  - `breast`: Zenodo **`5887359`** (`PHENOMENO` `Breast3DMatrix.mat`, `221×197×218`, resolusi native `0.7×0.7×0.8 mm`, MRI T1w pasien *invasive ductal carcinoma* asli `label=64`). MD5 ZIP terverifikasi (`73919e0ec169ae6bbb4c79e3ff5a5590`).
  - `extremity_calf` (*betis*): **`BodyParts3D`** (`CC BY-SA 2.1 JP`) — `right_leg_skin_remesh25k.stl` + `tibia` + `fibula` + `gastroc_medial/lateral` + `soleus` + `tibialis_ant` (`279,513` tris).
  - `extremity_thigh` (*paha*): **`BodyParts3D`** (`CC BY-SA 2.1 JP`) — `right_leg_skin_remesh25k.stl` + `right_femur` (`62,675` tris).
  - `extremity_forearm` (*lengan bawah*): **`BodyParts3D`** (`CC BY-SA 2.1 JP`) — `full_body_skin_FMA7163.stl` (`1,586,498` tris, cropped right arm) + `radius` + `ulna` + `brachioradialis`.
- **Database Dielektrik Ilmiah (`10 kHz` & `100 kHz`):**
  - Sumber primer: **`IT'IS Database V5.0`** (Zenodo **`21376087`**, `cc-by-4.0`, `itis_v5_cole_cole_SI.csv`, `112` jaringan, 4-dispersion Cole–Cole) + literatur *peer-reviewed* (`Gabriel 1996c`, `Yang 2016/2017`, `Surowiec 1988 / Jossinet 1996–1998`).
  - File baku: [`configs/dielectric_multimode.json`](../configs/dielectric_multimode.json) *(terpisah dari `configs/dielectric_params.json` agar Stage 3A–3D tetap frozen)*.
- **Dual-Interface Physics Solver (`src/fvm3d_cem.py`):**
  - Mendukung **Sabuk Sirkular `ring_g2a`** (16-el staggered 2-ring) dan ***Patch* Planar `planar_4x4`** (`build_planar_patch_4x4_electrodes` + `collect_all_exposed_faces`, proyeksi langsung ke kulit 3D asli).
  - Verifikasi 9/9 *forward solve* (`verify_dual_sensors_physics.py`): **resiprositas kompleks `8.58e-10 .. 2.62e-09`**.
  - Cross-check **MATLAB R2025a + EIDORS v3.12 (`-nojvm -nosplash -batch`) + Netgen 5.3**: `EIDORS_REAL_ANATOMY_SMOKE_ALL_PASS` (`SAH262` + `adult_male_16el_lungs`).
- **Visual QA & Dashboard 3D:**
  - Penampang resolusi tinggi (`159×171` – `221×197 px`): `eidors_pipeline/demo_outputs/real_anatomies_overview_hr.png`.
  - 6 dashboard **3D Glass-Mesh** (`render_3d_digital_twin.m`): `twin_3d_{cranial_ring,thorax_ring,breast_planar,calf_dual,thigh_dual,forearm_dual}.png`.
  - Laporan visual & PDF 8 halaman di Doop Design (`c557TsSoAt`) → [`EIT_Project_Progress_Roadmap.pdf`](../EIT_Project_Progress_Roadmap.pdf).

### 1.2 Matriks 9 Pasang Dataset Gate 0 (`800` sampel / pasang × `2` protokol = `18` file `.npz`)

Setiap pasang menghasilkan **2 file** di `eidors_pipeline/data/gate0_dual/` (gitignored):
- `gate0_<name>.npz` → **`opp_unique_d8` (`96 ch`)** *(screening / primary)*
- `gate0_<name>_skip5.npz` → **`skip5_d6` (`192 ch`)** *(konfirmasi / lokalisasi)*

| # | Nama Pasang | Mode | Sub-Anatomi | Sensor | `n_act` | Status | `MW-vs-NL` (`cos` / `rel`) | Med `|ΔV_100k|` Pos (`opp8`) | `2cls` (`-1:0:1`) |
|---|---|---|---|---|---:|---|---|---|---|
| 1 | `cranial_ring` | `cranial` | `head` | `ring_g2a` | `18,462` | **DONE ✅** | `0.99999` / `0.0076` | `0.6113%` | `320:120:360` (`1:3`) |
| 2 | `thorax_ring` | `thorax` | `thorax` | `ring_g2a` | `17,303` | **DONE ✅** | `0.99680` / `0.3534` | `2.0085%` | `320:160:320` (`1:2`) |
| 3 | `calf_ring` | `extremity` | `calf` | `ring_g2a` | `29,320` | **DONE ✅** | `0.99995` / `0.1145` | `2.3905%` | `320:160:320` (`1:2`) |
| 4 | `thigh_ring` | `extremity` | `thigh` | `ring_g2a` | `27,046` | **DONE ✅** | `0.99975` / `0.1228` | `2.7929%` | `320:160:320` (`1:2`) |
| 5 | `forearm_ring` | `extremity` | `forearm` | `ring_g2a` | `20,722` | **DONE ✅** | `0.99924` / `0.2083` | `3.3065%` | `320:160:320` (`1:2`) |
| 6 | `breast_planar` | `breast` | `breast` | `planar_4x4` | `15,543` | **DONE ✅** | `0.99819` / `0.2404` | `4.9793%` | `320:160:320` (`1:2`) |
| 7 | `calf_planar` | `extremity` | `calf` | `planar_4x4` | `29,320` | **DONE ✅** | `0.99997` / `0.1276` | `0.2529%` | `320:160:320` (`1:2`) |
| 8 | `thigh_planar` | `extremity` | `thigh` | `planar_4x4` | `27,046` | **DONE ✅** | `0.99673` / `0.3034` | `0.4324%` | `320:160:320` (`1:2`) |
| 9 | `forearm_planar` | `extremity` | `forearm` | `planar_4x4` | `20,722` | **DONE ✅** | `0.99805` / `0.3071` | `0.2611%` | `320:160:320` (`1:2`) |

*(**Total terverifikasi:** **9/9 pasang = `18` file `.npz` (`62.34 MB`)**, `Normal` median `|ΔV_100k| = 0.0258–0.0260%` [noise `72 dB`]. Terlihat validasi fisika nyata: `ring_g2a` `6–13×` lebih kuat di dalam tungkai berotot, sementara `planar_4x4` unggul kuat di `breast` [`4.98%`]. Catatan: semua `9` pasang punya imbalance `2cls` `1:2` atau `1:3`, sehingga tim ML **wajib** memakai *balanced BCE* di Step 3!)*

---

## 2. Skema Data Baku Gate 0 (Kontrak Strict `.npz` / `.mat` v7)

Divalidasi ketat oleh [`src/dataset_schema.py`](../src/dataset_schema.py) (`load_gate0_dataset()` & `validate_gate0_dataset()`). **Dilarang mengubah nama field atau arti sumbu** agar kode Lapis 1, 2, dan 3 langsung kompatibel.

| Field | Shape | Dtype | Satuan / Rentang | Definisi & Invarian Wajib |
|---|---|---|---|---|
| `V_10k` | `(N, M)` | `complex128` | Volt (scaled `I=1 A` basis) | Tegangan batas kompleks pada **`10 kHz`** (`M=96` atau `192`). Wajib finite (tanpa NaN/Inf). |
| `V_100k` | `(N, M)` | `complex128` | Volt | Tegangan batas kompleks pada **`100 kHz`**. |
| `V_ref_10k` | `(S, M)` | `complex128` | Volt | Baseline **sehat** per subjek (`S=5`) pada `10 kHz`. |
| `V_ref_100k` | `(S, M)` | `complex128` | Volt | Baseline **sehat** per subjek (`S=5`) pada `100 kHz`. |
| `label_bin` | `(N,)` | `int64` | `{0, 1}` | `0` = Normal (40%), `1` = Abnormal/Anomali (60%). |
| `label_2cls` | `(N,)` | `int64` | `{-1, 0, 1}` | `-1` = Normal, **`0` = Resistive/Clot/Air**, **`1` = Conductive/Tumor/Fluid/Edema**. |
| `pathology_id` | `(N,)` | `int64` | `0..4` | `0` = Normal; `1..4` mengikuti `configs/dielectric_multimode.json`. |
| `sector8` | `(N,)` | `int64` | `{-1, 0..7}` / `{-1, 0..3}` | Untuk `ring_g2a`: **8 sektor sudut** `0..7` (`45°`/sektor).<br>Untuk `planar_4x4`: **4 kuadran (`2×2`)** `0=UL, 1=UR, 2=BL, 3=BR` di bawah *patch*. `-1` untuk Normal. |
| `lesion_xyz_r` | `(N, 4)` | `float64` | `mm` | `[x_mm, y_mm, z_mm, radius_mm]` (`[0,0,0,0]` untuk Normal). |
| `mask_3d` | `(N, 64, 64)` | `uint8` | `{0, 1}` | Ground-truth 2D/axial mask lesi ter-align dengan `anatomy_slice` (**untuk Lapis 3 Deep Learning & overlay**). |
| `anatomy_slice` | `(64, 64)` | `uint8` | label jaringan | Irisan label anatomi bidang sabuk (di-resample dari HR `anatomies_hr/*_hr.npz`). |
| `meta_shift` | `(N, 3)` | `float64` | `[deg, mm, scale]` | `[d_theta_deg, d_z_mm, zl_scale]` metadata perturbasi sabuk/kontak. |
| `subject_id` | `(N,)` | `int64` | `{0, 1, 2, 3, 4}` | Indeks subjek ke `V_ref_*`. |
| `el_xyz_mm` | `(16, 3)` | `float64` | `mm` | Koordinat pusat 16 elektroda fisik 3D pada kulit asli. |
| `extent_mm` | `(4,)` | `float64` | `mm` | `[xmin, xmax, ymin, ymax]` untuk memetakan `(x, y)` ↔ `mask_3d`/`anatomy_slice`. |
| `mode` | scalar `str` | str | `cranial\|thorax\|breast\|extremity` | Mode anatomi utama. |
| `sub_anatomy` | scalar `str` | str | `head\|thorax\|breast\|calf\|thigh\|forearm` | Sub-anatomi spesifik. |
| `sensor_type` | scalar `str` | str | `ring_g2a\|planar_4x4` | Tipe antarmuka sensor 16-elektroda. |
| `protocol` | scalar `str` | str | `opp_unique_d8\|skip5_d6` | Pola eksitasi (`M=96` atau `192`). |
| `provenance` | scalar `str` | str | tag | Asal geometri + solver (mis. `SAH262_REAL_3D_HEAD\|ITIS_V5_0_MW_BORN`). |

> **Catatan versi HR:** File `eidors_pipeline/data/anatomies_hr/<key>_hr.npz` (`159×171` – `221×197 px`) adalah *single source of truth* untuk overlay visual tajam & ekspor mask resolusi penuh jika Lapis 3 (U-Net/GNN) membutuhkannya.

---

## 3. Aturan Anti-Leakage & Split Wajib (STRICT)

Gunakan **selalu** `split_disjoint_subjects()` dari `src/dataset_schema.py`:

| Split | `subject_id` | Rasio / Sampel per Pasang | Aturan Wajib |
|---|---|---:|---|
| **`train`** | **`0, 1, 2`** | `3 × 160 = 480` | Hanya boleh dipakai untuk training bobot, fitting `P⊥` (`U_nuis`), dan normalisasi `in_scale`. |
| **`val`** | **`3`** | `1 × 160 = 160` | Hanya boleh dipakai untuk *early stopping*, tuning hyperparameter, & kalibrasi ambang **`shape_max95_Mval`**. |
| **`test_unseen`** | **`4`** | `1 × 160 = 160` | **Terkunci (*blind*).** Tidak boleh dilihat saat training, scaling, atau fitting `P⊥`. Memuat baris **exact nonlinear 3D** untuk cek *inverse crime*. |

**Aturan Tambahan (Anti-Slip):**
1. **Dilarang** melakukan `train_test_split` acak melintasi `subject_id` (itu menimbulkan *data leakage* antar subjek!).
2. **Dilarang** mencampur dataset pengukuran EIT asli (`KIT4/KIT5`, `Nolte`, `18407993`, `19934632`, `25648244`, `UCLH Stroke`) ke dalam split `train` sintetis — simpan khusus untuk **Validasi B (*held-out sim-to-real*)**.
3. **Wajib** catat & laporkan imbalance `label_2cls`! Contoh pada **`cranial`**: ada `1` patologi resistif (`hemorrhage_clotted`, 25%) vs `3` patologi konduktif (`75%`) → **rasio `1:3`**. Tim ML **wajib** memakai *class weighting* / *balanced BCE* untuk head `2cls` (jika tidak, `bal2` jatuh ke `0.500`!).

---

## 4. Transparansi Dielektrik & Batasan Jujur (Wajib Dibawa ke KTI)

Setiap patologi di [`configs/dielectric_multimode.json`](../configs/dielectric_multimode.json) membawa tag status ilmiah:

- **Terverifikasi primer `IT'IS V5.0` (Zenodo `21376087`):** semua jaringan sehat (`compact_skull`, `csf`, `white_matter`, `muscle`, `fat`/`SAT`, `cortical_bone`, `connective_tissue`, `lung_inflated`, `heart_muscle`, `blood`, `breast_fat`, `breast_gland`), `hemorrhage_fresh`, `hematoma_fresh`, `pneumothorax` (`air` diregularisasi `1e-4 S/m`).
- **`VERIFIED_ITIS_V5_0_*_PROXY`:** `scalp` (`muscle` proxy), `pleural_effusion` (`bile` ionic fluid `1.4 S/m` proxy), `pulmonary_edema_defl` (`lung_deflated` proxy), `breast_cyst_fluid` (`ionic fluid` proxy).
- **`LITERATURE_RANGE_PARAMETRIC_EPS`:** `breast_carcinoma` (`0.28→0.35 S/m` sesuai `Surowiec 1988` `0.2–0.4 S/m @ 100 kHz` / `Jossinet 1996–1998`; `ε_r` bracket kelenjar).
- **`APPROX_DIGITIZED_CROSS_SPECIES_BRACKET`:** `hemorrhage_clotted` / `hematoma_clotted` (`Yang 2016/2017`, *ex vivo* rabbit clot).
- **`NEEDS_MANUAL_CITATION_CHECK` / `PARAMETRIC_PATHOLOGY_BRACKET`:** `glioblastoma`, `vasogenic_edema`. *(Wajib ditulis transparan di Bab IV/Keterbatasan KTI!)*
- **`PARAMETRIC_BRACKET` / `PARAMETRIC_MIXING_BRACKET`:** `fibrotic_resistive` (payudara), `soft_tissue_edema` (ekstremitas).
- **Keterbatasan dataset Gate 0 saat ini:** perturbasi `meta_shift` pada `generate_gate0_dual.py` saat ini memodelkan **skala kontak common-mode + noise putih `72 dB` + variasi konduktivitas subjek ±12%**. Sebelum klaim ketahanan penuh di *real hardware*, tim ML **perlu menambahkan stress-test `J_th`/`J_ax`/`J_zl` (geser sabuk mekanis & elektroda lepas `e0`) + *correlated drift* (`ρ = 0.5–0.8`)** saat evaluasi!

---

## 5. Daftar Dataset Pengukuran Asli (Validasi B — Held-Out Akhir)

| Zenodo ID | Ukuran | Lisensi | Kegunaan Validasi Akhir |
|---|---:|---|---|
| `24120439` *(KIT4/KIT5)* | `200.9 MB` | `cc-by-4.0` | Forward & resiprositas tangki/kepala 3D |
| `14833292` *(Nolte fdEIT)* | `1.04 GB` | `cc-by-4.0` | Kalibrasi `c_i` segar vs basi, fase kompleks `1/500 kHz`, fault `e0` |
| `18407993` *(Breast)* | `0.96 MB` | `cc-by-4.0` | Noise floor `breast` (`43.31 dB`, *magnitude-only*) |
| `19934632` *(Tissue EIT)* | `6.83 MB` | `cc-by-4.0` | *Drift* berkorelasi (`mean_r = +0.74..+0.83`) & kuantisasi fase `1°` |
| `25648244` *(Forearm EIT)* | `188.1 MB` | `cc-by-4.0` | Cross-check mode lengan bawah *(rilis 2026-12-26; belum diaudit)* |
| `1199529` / `1199630` *(UCLH Stroke)* | `64.0 GB` | `cc-by-4.0` | Pasien stroke manusia asli *(hanya selective pull di Google Colab)* |

---

## 6. Roadmap Lanjutan STRICT untuk Tim ML (Beserta Kriteria Lulus)

Urutan kerja wajib diikuti berurutan — **jangan lompat ke tahap berikutnya sebelum *Exit Gate* terpenuhi**:

### Step 1 — Kunci Kelengkapan Dataset Gate 0 (Tim Dataset)
- **Tindakan:** Selesaikan seluruh 9 pasang di `generate_gate0_dual.py` (`--n-per-subj 160`, total `18` file `.npz`).
- **Perkuat perturbasi (rekomendasi sebelum training final):** Tambahkan injeksi **geser sabuk aktual via `build_adjoint_jacobians_all` (`J_th`, `J_ax`, `J_zl`)**, *fault* **`e0` (`100×`)**, dan **multi-SNR (`60, 68, 72, 75, 78 dB`) + *drift* berkorelasi `ρ = 0.5`** sebagai subset uji terpisah (`test_stress`).
- **Exit Gate 1:** `9/9` pasang lulus `load_gate0_dataset()` (0 NaN/Inf), `MW-vs-NL cos >= 0.95` & tercatat di `gate0_manifest.json`, `subject_id` `0..4` lengkap.

### Step 2 — Lapis 1: Robustness Core (Tim ML)
- **Tindakan:** Terapkan `calibrate_ci_complex` (per subjek) → `fit_train_null_pperp` (train-only `U_nuis`, uji `Ens_M_r32` vs `r=12/24`) → `rank1_detrend` (wajib pakai `cal_frames K≥8`, **jangan** blind batch SVD!) → `energy_floor` gate runtime → masking elektroda lepas `e0`.
- **Objektif & Exit Gate 2:**
  - `c_i` suppression menghilangkan *gain/phase* AFE mismatch (`< 1e-10` residual ideal).
  - Retensi sinyal lesi pasca-`P⊥` >= **`50%`** pada mayoritas skenario.
  - Evaluasi `energy_floor` gate berhasil memisahkan input nol / sabuk lepas dari lesi valid.

### Step 3 — Lapis 2: Training & Validasi TinyML Multi-Mode (Tim ML)
- **Model yang direkomendasikan:**
  - **`ring_g2a` (5 mode):** `src/circ_cnn_shared.py` (`SharedEquivCircCNN` `H8`, ~`1.64 KiB` est., ~`14.9k` MACs) — **perhatikan**: gunakan ambang `>= 0.5` untuk probabilitas *sigmoid* `2cls` dari `forward_int8_sim`! *(Koreksi audit: `SharedEquivCircCNN.fit()` **sudah** menghitung `pos_wc = n_neg / n_pos` di `src/circ_cnn_shared.py:839-842` dan meneruskan `pos_weight_2cls=pos_wc` saat training di `:876`, sementara `pos_weight_2cls=1.0` hanya dipakai pada `M_val` checkpoint loss di `:901`. Hasil `bal2_i8 = 0.500` sebelumnya berasal dari bug ambang `>= 0.0` pada probabilitas `[0, 1]` di `run_gate0_dual_eval.py:107`.)*
  - **`planar_4x4` (4 mode):** `src/planar_tinyml.py` (`TinyPlanarMLP`, starter sudah ada) — evaluasi `P1` (`96 ch`) vs `P2` (`192 ch`) pada lokalisasi kedalaman (`PE_z mm`).
- **Objektif & Exit Gate 3 (di `test_unseen` `subject_id=4` `int8_sim`):**
  - `AUROC >= 0.90` (`cranial`/`thorax`/`breast`/`extremity` @ `72–75 dB`).
  - `Actual Spec >= 0.93–0.95` dengan kalibrasi **`shape_max95_Mval`** (bukan `val_th_95` naif).
  - **`audit_zero_and_white_noise_fpr(...)`**: `flagged == False` (`prob_zero` & `wnFPR` tercatat jujur).
  - `2-Class (Resistive vs Conductive)` **balanced accuracy `>= 0.85`** (laporkan *per-class recall*!).
  - Lokalisasi: `Sector8±1 >= 0.75` (ring) & `Quad4 >= 0.70` (planar), plus `PE median (mm)` jujur.
  - Gap `train → test_unseen` terkendali (tidak *overfit* parah).
  - Seluruh angka ukuran/latensi tetap diberi tag `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`.

### Step 4 — Lapis 3: Deep Learning Eksplorasi (PC/Cloud GPU, Opsional)
- **Prasyarat:** Gate 0 sudah menyimpan **`mask_3d` (`64×64`)** & `anatomy_slice` → gunakan `export_dl_tensors()` di `src/multimode_pipeline.py`!
- **Objektif:** Uji **U-Net / GNN / Learned Unrolled Recon** untuk menghasilkan peta rekonstruksi 2D/3D tajam + *uncertainty map* dan bandingkan jujur terhadap TinyML `int8` & `TinyGN`.

### Step 5 — Validasi Akhir (Sim-to-Real, UI Demo, ESP32-S3 & KTI)
- **Validasi B (*held-out*):** Uji ketahanan *domain transfer* pada `KIT4/KIT5`, `Nolte`, `18407993`, `19934632`, dan inspeksi `25648244`. Laporkan gap SNR nyata vs target secara jujur.
- **UI Demo Interaktif:** Bangun UI pilih-mode (`Cranial/Thorax/Breast/Calf/Thigh/Forearm` × `Ring/Planar` × `opp8/skip5` + slider gangguan) yang memanggil bobot tervalidasi **real-time**.
- **Deploy ESP32-S3 / STM32:** Export bobot `int8` + *scale* + `P⊥` ke C header (`.h`), jalankan di board fisik, ganti tag `ESTIMATED_INT8_BYTES` → **hasil ukur fisik asli**.
- **Integrasi KTI MTIC 2027:** Masukkan seluruh tabel/grafik & dashboard **3D Glass-Mesh** (dengan pin prediksi TinyML nyata) ke **Bab IV–V**.

---

## 7. Quickstart & Perintah Verifikasi (Untuk Rekan Tim)

```powershell
# 1. Generate sisa pasangan Gate 0 (mis. 1 pasang atau 'all'):
python eidors_pipeline/generate_gate0_dual.py --pair thorax_ring --n-per-subj 160
python eidors_pipeline/generate_gate0_dual.py --pair all --n-per-subj 160

# 2. Validasi skema & split anti-leakage (semua file .npz di gate0_dual/):
python -c "
import pathlib, numpy as np
from src.dataset_schema import load_gate0_dataset, split_disjoint_subjects
for p in sorted(pathlib.Path('eidors_pipeline/data/gate0_dual').glob('*.npz')):
    ds = load_gate0_dataset(p)
    sp = split_disjoint_subjects(ds.subject_id, train_subjects=(0,1,2), val_subjects=(3,), test_subjects=(4,))
    u, c = np.unique(ds.label_2cls, return_counts=True)
    print(f'{p.name:36s} {ds.sensor_type:10s} {ds.protocol:13s} N={ds.n_samples} M={ds.n_channels} 2cls={dict(zip(u.tolist(), c.tolist()))} ok')
"

# 3. Jalankan unit test skema, planar 4x4 & pipeline:
python -m unittest tests.test_planar_patch_4x4 tests.test_multimode_pipeline -v
```

### Catatan Hasil Awal (`cranial_ring` Smoke Only — Reference Baseline, Belum Final)
Sebelum fokus dipindahkan kembali ke dataset, 1 *smoke check* cepat `SharedEquivCircCNN` (`1,684 B` est.) pada `cranial_ring` (`800` sampel, `72 dB`, **tanpa** class-weight `2cls`!) menghasilkan:
- `opp_unique_d8`: `AUROC = 0.996`, `R = 0.979`, `Spec = 0.906`, `S8 = 0.688` (`±1: 0.917`), `PE = 20.5 mm`, **`2cls = 0.500`** *(bug imbalance 1:3 — wajib diperbaiki oleh tim ML di Step 3!)*.
- `skip5_d6`: `AUROC = 0.988`, `R = 0.958`, `Spec = 0.922`, `S8 = 0.604` (`±1: 0.823`), `PE = 34.7 mm`, **`2cls = 0.500`** *(bug imbalance 1:3 yang sama)*.
