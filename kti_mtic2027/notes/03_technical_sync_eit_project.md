# 03 — Audit & Sinkronisasi Angka Teknis `EIT-Project`

Dokumen ini mengunci seluruh angka eksperimen, parameter dielektrik, hasil validasi dataset publik, dan keterbatasan jujur langsung dari repositori `HyoSeop1488/EIT-Project` (`HEAD` dasar: `db1b743`; eksplorasi: `0a5e530`). Seluruh angka pada KTI MTIC 2027 wajib merujuk dokumen ini tanpa fabrikasi.

---

## 1. Batas Kode Inti vs Eksplorasi *Read-Only*
- **Kode inti (`../src/`, `../configs/`, `../notebooks/`):** Masih berada pada **Stage 3A baseline** (`adj_d1` 208 kanal, 2D PEM, `MLP int8` gabungan `24.024 B` / `23,5 KiB`). Seluruh **12 slot dual-frekuensi (10/100 kHz)** di `../configs/dielectric_params.json` masih `null` (`UNVERIFIED_NEEDS_LITERATURE`).
- **7 studi eksplorasi (`../eit_audit/stage1c_ext/stage1c_c/` & `../eit_audit/stage3b_explore_*/`):** Berstatus *read-only checkpoint* (`0a5e530`), belum dipromosikan ke `src/`/`configs/` (`Step 3B-1`).
- **Ruang Lingkup MVP Eksperimen:** Deteksi anomali biner (*Normal* vs *Indikasi Anomali*) + lokalisasi kasar (8 sektor 45° / 4 kuadran 90°) menggunakan sabuk sirkular 16 elektroda (`22,5°` spasi) pada dua mode prioritas: (1) **ekstremitas** (*homogeneous soft-tissue proxy* `0,25 S/m`) dan (2) **kranial** (proksi kepala 2 lapis → 4 lapis elips → MRI 3D 6-kompartemen). Klasifikasi subtipe patologi penuh dan *patch* planar 4×4 dinyatakan secara jujur sebagai desain modular/tahap lanjutan.

---

## 2. Audit Dataset Publik & Validasi Data Nyata

Total dataset publik diaudit: **218 slug unik Kaggle** (`stage1a` + `stage1a_broad`, `0` Tier A, `10` Tier B; inspeksi file `688,98 MB` SI di `stage1b`) + **168 rekaman eksternal** (`56` Zenodo + `112` Hugging Face di `stage1c_ext`; 12 file utama Zenodo diunduh & diverifikasi MD5 `1.263,98 MB` SI di `stage1c_c`).

| Dataset Publik (Lisensi) | Peran Validasi | Metrik Terverifikasi | Status / Catatan Kritis |
|---|---|---|---|
| **Tangki Nolte** (Zenodo `14833292`, `cc-by-4.0`, 16-el, 1 & 500 kHz) | Transfer *zero-shot* `int8` & *in-domain* `fdEIT` 5-fold GroupKFold (`stage1c_c_report.md`) | • **Zero-shot `ext_bin_MLP32_16` (`int8`):** AUROC **`0,8910`** (`PLA 1 kHz` vs `mean(\|noise\|)`), **`0,9255`** (`Potato 1 kHz` vs `mean(\|noise\|)`), **`0,9327`** (`Potato 1 kHz` vs `mean(Re(noise))`) → rentang **`0,891–0,933`**.<br>• Zero-shot S8 (`PLA`, `flip+180°`): **`0,498`** (`±1`: `0,604`; `4×` acak).<br>• **In-domain `Potato fdEIT raw (500−1 kHz)` (`complex 416d`, pos-grp):** Akurasi S8 **`92,2%`** (`±1`: `100%`), Q4 **`96,3%`**, median galat sudut **`2,62°`**, `PE/R` **`0,034`** (turun `2,4×` vs `tdEIT` `0,083`); `4×4` block CV: S8 **`80,7%`**, median **`4,48°`**. | **TERBUKTI (data tangki nyata).** Tidak ada data *empty-tank noise* 500 kHz sehingga AUROC biner `fdEIT` dihilangkan secara jujur. `potato_target.pkl` memiliki rotasi fase `+155,7°`, penguatan kanal `0,55–2,84×` (`p10–p90`), dan lonjakan `+3,0%` antar-sesi Run 5→6. |
| **Saline Phantom 16-el** (`eehernandez/eit-signal-reconstruction` `1022.1`, `CC-BY-SA-4.0`) | Lokalisasi *strided 5-fold* non-bocor (`722` blok bersih, `stage2b_report.md`) | • Kuadran-4 (`Q4`): **`84,56%`**<br>• Sektor-8 (`S8`): **`76,98%`** (`±1`: `93,24%`)<br>• Median galat sudut: **`9,76°`** | **TERBUKTI (data fantom nyata).** Block 0 rusak (dibuang), clipping `0,311%` di 4095, tanpa referensi tangki kosong, frekuensi pembawa `UNVERIFIED`. |
| **KIT4 / KIT5 HeadPhantom** (Zenodo `24120439`, `cc-by-4.0`, 16-el & 32-el 3D) | Uji atenuasi tengkorak 3D nyata (`stage1c_c_report.md`) | • Repeatabilitas KIT5: **`0,038%–0,109%`**<br>• Pola frontal `non-uniform` memangkas atenuasi tengkorak (`6,94×` Small / `4,51×` Large vs `skip-1` `11,15×` / `7,00×`) → penetrasi tulang frontal **`1,8–1,9×`** lebih besar. | **TERBUKTI (data fantom kepala 3D nyata).** Frekuensi eksitasi `UNKNOWN` di seluruh dokumentasi. |
| **Gerak Manusia 100 kHz** (`liuxx012`, `CC BY-NC 4.0`) | Kalibrasi lantai derau gerak (`stage1b_report.md`) | • CV gerak kaki: **`0,91%`**<br>• CV gerak lengan: **`2,90%`** (`fs ≈ 20 Hz`) | **TERBUKTI.** Derau gerak nyata berkorelasi temporal (bukan AWGN murni). |
| **Breast Tissue Impedance** (`tarktunataalt`, `CC-BY-SA-4.0`) | Proksi klasifikasi jaringan biologis (`105` baris unik) | • `car` vs rest MLP AUROC: **`0,9732`** | Fitur ringkasan turunan (bukan sapuan mentah); baris duplikat #60 dibuang. |
| **Cole-Cole Spectra** (`yutingpei`, `CC-BY-NC-SA-4.0`) | Benchmark denoising kompleks (`120` spektra) | • Hankel top-5 `s₀..s₄`: `rel_err` median **`0,738%`**, korelasi `r` median **`0,999992`** | Validasi proksi Hankel-SVD pada spektra kompleks berderau 1–3%. |

---

## 3. Baseline TinyML `int8` (Stage 3A) vs Arsitektur Baru `CircCNN_tiny + TinyGN` (Stage 3B)

### 3.1 Baseline Kanonik Stage 3A (`adj_d1` 208 ch, `F1_dv_norm`, `test_mesh n_layer=10`)
Sumber: `../eit_audit/stage2b/results/tinyml_int8_audit.csv`, `../eit_audit/stage3a/stage3a_report.md`.
- **Ekstremitas:** Binary `MLP(32,16)` `int8` AUROC **`0,91696`** (`40 dB`) / `0,76531` (`30 dB`), `7.576 B`; Sector8 `MLP(64,32)` `int8` Acc **`0,75000`** (`40 dB`) / `0,47500` (`30 dB`), `16.448 B`.
- **Kranial (2 lapis):** Binary `MLP(32,16)` `int8` AUROC **`0,76919`** (`40 dB`) / `0,61692` (`30 dB`); Sector8 `MLP(64,32)` `int8` Acc **`0,56000`** (`40 dB`) / `0,32250` (`30 dB`).
- **Total ukuran per mode:** **`24.024 B` (`23,5 KiB`)**, **`22.800` MACs/frame** (`|ΔAUROC| ≤ 0,0002`, `|ΔAcc| ≤ 0,0025` vs `fp32` @ `40 dB`).
- **Frame averaging (`K = 64`, `base = 30 dB` → eff. `48,06 dB`, `cranial F1 LogReg`):** AUROC naik `0,5915 → 0,8478`; pada `Spec = 0,955`, tumor-only AUROC **`0,9436`** (`recall 77,0%`), edema-only **`0,7520`** (`recall 30,0%`).

### 3.2 Optimalisasi Pola Eksitasi & Fitur (`stage3b_explore_physics` & `stage3b_explore_ml`)
- **`skip3_d4` (`192 ch`) vs `adj_d1` (`208 ch`):** Pada proksi kranial 2 lapis, sinyal tumor naik **`1,94×`** (`0,912%` vs `0,470%`), galat sudut turun separuh (**`8,95°` vs `17,73°`**), akurasi S8 naik **`+20,5 pp`** (`0,695` vs `0,490`), serta menekan distorsi sabuk **`19,4–23,2%`** (kranial 2L) dan **`20,1–33,8%`** (*jitter/stretch* ekstremitas).
- **4-layer elliptical CEM head (`a/b = 1,18`, `10 mm` tumor):** `skip5_d6` menghasilkan magnitudo mentah `‖ΔU‖` **`5,5×`** lebih besar (`5,54×`) daripada `adj_d1`.
- **Urutan relatif eksitasi (`rel-order = (m − ex_a) % 16`):** Membuat rotasi sabuk menjadi operasi `np.roll` eksak (`err = 0`), memungkinkan konvolusi melingkar (*circular 1D CNN*).
- **Verdict jujur `F2_hankel_svd` (`32d`):** Unggul pada model linear berkontras campur `+/−` pada `adj_d1` (`LogReg 0,867`, `Ridge PE/R 0,187`), namun kalah dari `F1_signed`/`F_abs` pada `skip3_d4` dan lebih lambat (`0,6107 ms/f` vs `0,0031 ms/f`).

### 3.3 Duet TinyML Terbaik: `CircCNN_tiny + TinyGN` (`stage3b_explore_tinygn`)
- **Konfigurasi `skip5_d6` (`192 ch`, `grid96_svd_k12_int8`, `p = 0,50`):**
  - Ukuran Flash `int8`: **`5.788 B` (`5,65 KiB`)** (`TinyGN 4.324 B` + `CircCNN_tiny 1.464 B`), **`17.580` MACs/frame** (<25% batas `24 KiB` MCU kelas ESP32-S3 / STM32 Cortex-M4).
  - Performa (`60 dB`, 2D 4-lapis CEM): AUROC biner **`0,982`**, `S8 = 0,710`, median `PE/R = 0,141` (tumor `PE/R = 0,072`).
- **Konfigurasi `hybrid_full` (`400 ch`, `grid48_svd_k8_int8`, `p = 0,00`):**
  - Ukuran Flash `int8`: **`5.968 B` (`5,83 KiB`)** (`TinyGN 4.036 B` + `CircCNN_tiny 1.932 B`), **`25.196` MACs/frame**.
  - Performa (`60 dB`, 2D 4-lapis CEM): AUROC biner **`0,986`**, `S8 = 0,743`, median `PE/R = 0,112` (tumor `PE/R = 0,054`).
- **Kuantisasi & *Shrinkage-to-Center*:** Penurunan kuantisasi `fp32 → int8_sim` **`≤ 0,0002` AUROC** di seluruh sel uji; cabang `TinyGN` (Gauss-Newton Tikhonov terkompresi SVD) menghilangkan bias penyusutan radial (*shrinkage-to-center*).
- **Status Jujur (Wajib Dicantumkan):** `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY` — **belum diukur pada Flash/SRAM/latensi MCU fisik**, dan audit AFE (`#4B`) **belum dilakukan**.

---

## 4. Temuan Fisika Kritis: *Jitter* Sabuk, `fdEIT` Simultan 10/100 kHz, & Redaman 3D

1. **Tembok *Jitter* pada `tdEIT` (1 Frekuensi):**
   - Pada `tdEIT`, *jitter* elektroda acak `±0,25°` memicu artefak **`1,05%` (`skip5_d6`) hingga `1,47%` (`adj_d1`)**; augmentasi *jitter* `±1,5°` menurunkan FPR `0,70 → 0,07` tetapi meruntuhkan *recall* `0,71 → 0,17`.
   - Konsekuensi: mode `tdEIT` mewajibkan **sabuk semikaku berindeks tetap** + *pre-scan contact impedance check* + referensi *baseline* per subjek (`V_ref_subj`; referensi global kranial menjatuhkan AUROC LogReg ke `0,5146`).
2. **Terobosan `fdEIT` Simultan 10/100 kHz + Kalibrasi Kompleks Per Kanal $c_i$ (`stage3b_explore_fdeit`):**
   - Pada `thin_fine` (`skip5_d6`), akuisisi **simultan** 10/100 kHz dengan kalibrasi $c_i$ menekan artefak *jitter* `±0,25°` sebesar **`84,9×`** (`flat_z`: `1,038% → 0,0122%`) dan **`41,8×`** (`yang_z` dengan dispersi $z_l(\omega)$: `0,0248%`).
   - Sebaliknya, akuisisi **asinkron** (`±0,50°`) justru memperburuk artefak menjadi **`2,924%`** (`skip5_d6`) / `2,980%` (`hybrid_full`).
   - Kalibrasi $c_i$ membersihkan *AFE gain/phase mismatch* model Nolte (`159,80% → 1,19×10⁻¹⁴%`). Darah beku (*clotted blood*) membalik fase **`+110,44°`** (`20 mm`) / **`+112,06°`** (`10 mm`), `ΔΔU_fd,c = 0,0944%`.
   - Margin SNR 2D `fdEIT` (`skip5_d6`, `thin_fine`, dB dari float mentah): **`60,5–74,8 dB` (`0 dB` margin)** / **`70,5–84,8 dB` (`+10 dB` margin)** untuk kasus dispersif `10–20 mm` (`0,0182%–0,0944%`), namun tidak mencakup kasus lemah/non-dispersif (`79,2–88,3 dB` @ `0 dB`).
   - **Batasan Wajib:** Simulasi `fdEIT` baru diuji pada **irisan 2D (`h_z = 1 m`)**; **`fdEIT` 3D berstatus `NOT_YET_TESTED`**.
3. **Validasi MRI 3D 6-Kompartemen (`WWU DUNEuro 3888381`, `odc-by`, `stage3b_explore_3d`):**
   - `885.214` simpul, `5,33 juta` tetrahedra, FVM `4,0 mm` (`60.222` voksel aktif, `h_z = 16 mm`, `reciprocity = 5,82×10⁻¹⁰`).
   - Penyebaran arus aksial 3D melemahkan sinyal **`14,1–19,9×`** untuk tumor `20 mm` (`0,0312%–0,0605%` → butuh SNR **`64,4–70,1 dB`** @ `0 dB` / **`74,4–80,1 dB`** @ `+10 dB`) dan **`20,6–88,9×`** untuk tumor `10 mm` kasar (`5–9` voksel → `79,2–87,9 dB` @ `0 dB`).
   - Di pusat otak 3D, `skip5_d6`/`opp_unique` tetap mengungguli `adj_d1` sebesar **`2,17–2,44×`** (`T10_ctr`) dan **`2,34–2,64×`** (`T20_ctr`).
   - **Batasan Wajib:** Hanya 1 subjek pria 49 tahun, resolusi `4,0 mm` FVM, kiralitas kiri/kanan `+Y/−Y` belum terverifikasi, dan **`tdEIT` saja**.

---

## 5. Status Parameter Dielektrik (`proposed_dielectric_params_verified.json`)
- **Terverifikasi primer (9 jaringan sehat, Gabriel et al. 1996c / IFAC App. C):** `blood`, `bone_cancellous`, `bone_cortical`, `brain_grey_matter`, `brain_white_matter`, `csf`, `fat`, `muscle` (termasuk proksi `scalp`), dan `skin`/`compact_skull` — belum dipromosikan ke `../configs/dielectric_params.json`.
- **Darah beku & impedansi kontak:** `hemorrhage` segar (`0,700 S/m`) vs beku (`0,07942 S/m` @ 50 kHz, Yang et al. 2016/2017; `ε_r = 5000` masih `PARAMETRIC_PLACEHOLDER`); impedansi kontak kulit-elektroda kepala manusia $z_l(\omega)$ (`420 − 430j Ω` @ 10 kHz → `96 − 26j Ω` @ 100 kHz, Yang et al. 2017 *PLoS ONE*).
- **Celah Terbuka (`NEEDS_MANUAL_CITATION_CHECK`):** Dispersi dual-frekuensi 10/100 kHz primer manusia untuk `glioblastoma` dan `vasogenic_edema` masih berupa *parametric pathology bracket* di repositori.
