# MASTER KNOWLEDGE BASE — QUICK-EIT (KTI MTIC 2027)

**Status Dokumen:** Sumber Kebenaran Induk (*Single Source of Truth*) — Terverifikasi 27 Desember 2026  
**Target Kompetisi:** Medical Technology & Innovation Competition (MTIC) 2027 — Subtema 01: Perangkat Medis & Instrumentasi Biomedis  
**Sinkronisasi Repositori:** `HyoSeop1488/EIT-Project` (`README.md`, `AGENTS.md`, `eit_audit/progress.md`, baseline Stage 3A `db1b743` & 7 studi eksplorasi `0a5e530`)  
**Berkas Pendukung:** [`01_slr_protocol_and_screening.md`](01_slr_protocol_and_screening.md) | [`02_literature_bank_apa7.md`](02_literature_bank_apa7.md) | [`03_technical_sync_eit_project.md`](03_technical_sync_eit_project.md)

---

## 1. Identitas Karya, Pergeseran Paradigma & Batasan Ruang Lingkup

### 1.1 Identitas Karya
- **Judul Final (ID):** *QUICK-EIT: Transformasi Electrical Impedance Tomography Menjadi Instrumen Skrining dan Pemetaan Lokasi Dini Anomali Jaringan Portabel Multimodal Berbasis Analisis Variabel Kompleks dan TinyML*
- **Judul Final (EN):** *QUICK-EIT: Transforming Electrical Impedance Tomography into a Multimodal Portable Tissue Anomaly Screening and Early Localization Instrument Based on Complex Variable Analysis and TinyML*
- **Ketentuan Wajib MTIC 2027:** Pengumpulan KTI Tahap 1 (**9 Januari 2027**); Tahap 2 Purwarupa & Video 10–15 menit 16:9 ≥720p *unlisted* (**26 Januari – 7 Februari 2027**); Grand Final / Demo Day *offline* (**22 Maret 2027**); format A4, Times New Roman 12 pt, spasi 1,5, margin 3 cm semua sisi, Abstrak ID & EN maks. 250 kata/bahasa (spasi 1, 3–5 kata kunci), sitasi **APA Style 7th Edition**, Turnitin **≤ 20%**.

### 1.2 Pergeseran Paradigma (*Task-Oriented Bioelectric Stethoscope*)
Selama beberapa dekade, adopsi klinis *Electrical Impedance Tomography* (EIT) di luar unit perawatan intensif (ICU) terhambat oleh sifat *ill-posed* masalah inversinya, resolusi spasial rendah, sensitivitas tinggi terhadap pergeseran elektroda, dan beban komputasi rekonstruksi citra anatomi penuh (Youssef Baby et al., 2024). **QUICK-EIT** mengusung pergeseran paradigma dari *"rekonstruksi citra anatomi penuh"* menjadi **"stetoskop bioelektrik portabel" berbasis triase (*task-oriented triage*)**:
- **Bukan pengganti MRI/CT** dan bukan alat diagnosis definitif, melainkan instrumen skrining lini pertama non-invasif, bebas radiasi pengion, dan portabel untuk mempercepat keputusan rujukan.
- **Keluaran langsung di mikrokontroler (*on-device*):** (1) indikator status anomali biner (*Normal* vs *Indikasi Anomali*) dan (2) peta lokasi sederhana (*mini location map* 4 kuadran 90° / 8 sektor 45°), memangkas kebutuhan rekonstruksi citra resolusi tinggi yang boros memori dan rentan artefak (selaras arah *task-oriented inference* Ikuno & Kaneko, 2026).

### 1.3 Definisi Terukur "Multimodal" & Kejujuran Ruang Lingkup MVP
1. **Multimodalitas Arsitektur Akuisisi & Sensor:**
   - **Spektroskopi dual-frekuensi simultan (10 kHz & 100 kHz)** dalam domain bilangan kompleks (magnitudo dan fase admitivitas $\gamma(\omega)$).
   - **Geometri sensor modular:** sabuk sirkular 16 elektroda (`22,5°` spasi) untuk ekstremitas dan kranial, serta rancangan modular *patch* planar 4×4 untuk jaringan superfisial.
2. **Multimodalitas Validasi *In Silico*:** Memanfaatkan *ground-truth prior* anatomi MRI 3D 6-kompartemen (WWU DUNEuro; Piastra et al., 2020) untuk menguji redaman arus aksial 3D terhadap model 2D.
3. **Ruang Lingkup Eksperimen MVP (Jujur & Terverifikasi):**
   - **Sudah diuji (`TERBUKTI` pada simulasi 2D/3D & data tangki/fantom nyata):** Deteksi anomali biner + lokalisasi kasar 4 kuadran / 8 sektor menggunakan sabuk sirkular 16 elektroda pada mode **ekstremitas** (*homogeneous soft-tissue proxy* `0,25 S/m`) dan **kranial** (2 lapis → 4 lapis elips CEM → 6-kompartemen MRI 3D).
   - **Tahap lanjutan (`DESIGN_SCOPE / NOT_YET_TESTED`):** Klasifikasi subtipe patologi penuh, validasi eksperimental *patch* planar 4×4, pengukuran fisik Flash/SRAM/latensi pada MCU fisik, audit *datasheet* AFE fisik (`#4B`), dan uji klinis subjek manusia.

---

## 2. Urgensi Klinis, Beban Ekonomi JKN & Kesenjangan Infrastruktur

Seluruh angka di bagian ini bersumber dari publikasi resmi pemerintah, organisasi internasional, dan jurnal *peer-reviewed* terverifikasi (sumber informal seperti Quora/Scribd telah disingkirkan).

### 2.1 Beban Ganda: Tumor Padat Stadium Lanjut & Penumpukan Cairan Patologis

| Kelompok Klinis | Beban Kasus & Mortalitas (Indonesia / Global) | Keterlambatan / Dampak Klinis | Dampak Ekonomi / Bukti Bioimpedansi | Sumber Primer |
|---|---|---|---|---|
| **Semua Kanker (Indonesia)** | **474.083** kasus baru; **283.299** kematian (MIR **59,8%**; **40,9%** insidensi Asia Tenggara) | **~70%** pasien kanker prioritas datang di Stadium III–IV | Klaim BPJS Kanker **Rp10,31 T** (2025; 7,19 juta kasus); proyeksi 5 kanker prioritas 2035: **Rp94,67–108,24 T** | IARC/WHO (2024); Kemenkes RI (2024); BPJS Kesehatan (2025) |
| **Kanker Payudara (#1 Insidensi RI)** | **93.236** kasus baru (19,7%); **38.012** kematian | Kesintasan 5 tahun RI **51,07%** (RSUP Dr. Sardjito) vs **84%–89,5%** (AS/Australia); median gejala-ke-diagnosis **7 bulan** (**25 bulan** di St. IV) | Biaya per pasien melonjak **2,09×**: St. I **USD 29.724** → St. III **USD 57.827** → St. IV **USD 62.108** | IARC/WHO (2024); Sinaga et al. (2017); Hutajulu et al. (2022); Kemenkes RI (2024) |
| **Kanker Paru (#1 Kematian RI)** | **58.446** kasus baru; **53.323** kematian (MIR **91,2%**) | Kohort RS rujukan RI: **82,5%–98,0%** datang pada Stadium III–IV | Beban mortalitas dan biaya terapi lanjut tinggi | IARC/WHO (2024); Kemenkes RI (2024) |
| **Sarkoma Jaringan Lunak (STS)** | Tidak dipisah di GLOBOCAN 2024 | Kohort RSUD Dr. Soetomo (n=106): **>50%** datang stadium lanjut (mortalitas 23,5%; rekurensi 33,8%) | Relevan dengan skrining massa superfisial ekstremitas | Data kohort RSUD Dr. Soetomo (tercatat pada `bahan/Riset Data dan Mitra QUICK-EIT.md`) |
| **Gagal Jantung & Edema Paru** | Prevalensi jantung SKI 2023 **0,85%**; gagal jantung klinis RI **>5%** (PERKI 2024) | **~90%** rawat inap AHF dipicu kongesti cairan; *readmission* RI **29%–44,4%** (mortalitas 30 hari 17%) | Klaim BPJS Jantung #1 (**Rp17,35 T**, 2025); *wearable* bioimpedansi beri peringatan dini **6,5–11,5 hari** sebelum rawat inap (spesifisitas **89,1%**, sensitivitas **70,0%**) | Kemenkes RI BKPK (2024); PERKI (2024); BPJS Kesehatan (2025); Giménez-Miranda et al. (2024) |
| **Gagal Ginjal Kronis (CKD)** | Prevalensi ≥15 thn **0,18%** (SKI 2023) | Retensi cairan antar-sesi dialisis memicu edema perifer & edema paru akut | Klaim BPJS Gagal Ginjal #2 (**Rp13,38 T**, 12,69 juta kasus, 2025) | Kemenkes RI BKPK (2024); BPJS Kesehatan (2025) |
| **TB Paru & Efusi Pleura** | RI peringkat **#2 dunia** (**1,09 juta** kasus; **125.000** kematian/thn, 10% beban global) | TB paru & keganasan penyebab utama efusi pleura di RI (insidensi global ~3.000/1 juta penduduk) | Skrining asimetri cairan pleura non-radiasi | WHO (2025) |
| **Limfedema Pasca-Kanker Payudara (BCRL)** | Insidensi global **16,6%–21,9%** (**23,6%–>50%** pasca-ALND); prevalensi nasional RI belum tersedia | Progresi *Stage 0–1* (reversibel) ke *Stage 2–3* (kronis/ireversibel) | **PREVENT RCT (3 thn):** skrining bioimpedansi menekan limfedema kronis **19,2% → 7,9%** (**−59%**, *p* = 0,016; catatan metodologis *open-label* dicatat berimbang) | Ridner et al. (2022); Knopf et al. (2026) |

### 2.2 Lonjakan Klaim Katastropik BPJS Kesehatan (2022–2025)
- Total klaim 7 penyakit katastropik BPJS Kesehatan melonjak lebih dari **2× dalam 3 tahun**: **Rp24,10 triliun (2022)** → **Rp37,28 triliun (2024)** → **Rp50,28 triliun (2025; 59,94 juta kasus)** dari total pengeluaran JKN Rp191,33 triliun (87% terserap di rumah sakit) (BPJS Kesehatan, 2025).
- Empat penyakit teratas menyerap **96,0% (Rp48,25 triliun)** anggaran katastropik 2025: **Jantung (Rp17,35 T)**, **Gagal Ginjal (Rp13,38 T)**, **Kanker (Rp10,31 T)**, dan **Stroke (Rp7,21 T)** — keempatnya berkaitan langsung dengan akumulasi cairan atau lesi massa/vaskular yang mengubah profil impedansi bioelektrik.

### 2.3 Kesenjangan Infrastruktur Diagnostik & Antrean Rujukan
- **Rasio pencitraan nasional:** Indonesia baru memiliki estimasi **1,11–2,0 unit MRI** dan **4 unit CT scan per 1 juta penduduk** — tertinggal **8–10×** di bawah rata-rata gabungan CT/MRI/PET negara **OECD (51 unit per 1 juta)** dan >30× di bawah **Jepang (184 unit per 1 juta)** (OECD, 2024, 2025).
- **Kesenjangan faskes primer & daerah:** **0% ketersediaan MRI/CT di 10.268 Puskesmas** dan **23.770 FKTP mitra BPJS**; hampir **59% dari 514 kabupaten/kota** belum memiliki CT scan minimal 64-slice siap layanan (SIHREN 2024–2025), sementara MRI masih terkonsentrasi di RS rujukan provinsi (Kemenkes RI, 2025). Disparitas penemuan kasus kanker JKN mencapai **3,26×** antara Jawa–Bali (**29,3/100.000**) dan Nusa Tenggara–Maluku–Papua (**9,0/100.000**) (Kemenkes RI, 2024).
- **Bukti antrean & keterlambatan di RS rujukan:**
  - **RSCM Jakarta (n = 294):** **86%** pasien kanker mengalami *treatment delay* (median **120 hari**), dengan **47%** keterlambatan diagnosis sistem (>30 hari) bersumber dari **waktu tunggu pencitraan radiologi** — penyebab tunggal terbesar di atas patologi anatomi (31%) dan biopsi (24%) (Gondhowiardjo et al., 2021).
  - **RSUP Dr. Sardjito Yogyakarta (n = 150):** Median gejala-ke-diagnosis kanker payudara **7 bulan** (**3 bulan** St. I/II → **10 bulan** St. III → **25 bulan** St. IV, *p* < 0,001); penundaan diagnosis ≥1 bulan menaikkan peluang stadium lanjut **3,03×** (OR = 3,03; 95% CI: 1,28–7,19; *p* = 0,012) (Hutajulu et al., 2022).

---

## 3. Strategi Mitra, Peta Jalan Implementasi & Kontribusi SDGs

### 3.1 Strategi *Beachhead Community* & Peta Jalan 3 Fase (*Land-and-Expand*)
1. **Fase 1 (2027 — *Beachhead Community*):** **Komunitas Penyintas Kanker Payudara (YKPI / Lovepink Indonesia)** untuk skrining dini limfedema lengan pasca-ALND (sabuk sirkular pada geometri silinder ekstremitas yang bersih dari redaman tengkorak dan artefak napas; ditopang bukti Level-1 PREVENT RCT −59%) dan skrining benjolan superfisial (*patch* planar), didampingi **RS Pendidikan (Poli Bedah Onkologi & Rehabilitasi Medik, mis. RSUP Dr. Sardjito / RSA UGM)** sebagai mitra validasi klinis (*gold-standard* & *need-finding*).
2. **Fase 2 (2028 — *Chronic Care Expansion*):** Ekspansi ke **Klub Prolanis BPJS & Posyandu Lansia** di FKTP mitra untuk pemantauan edema tungkai dan kongesti cairan pada pasien gagal jantung (*readmission* 29%–44,4%) dan gagal ginjal kronis (12,69 juta kasus BPJS), setelah algoritma kompensasi gerak napas dan variasi anatomi toraks dimatangkan.
3. **Fase 3 (2029+ — *National Primary Care Scale*):** Setelah tuntas uji klinis, sertifikasi keselamatan **IEC 60601-1**, dan izin edar **AKD Kemenkes RI** (Permenkes No. 62 Tahun 2017), ekspansi ke **10.268 Puskesmas, Klinik Pratama, dan PSC 119** (khususnya wilayah 3T) untuk memperkuat Transformasi Layanan Primer Kemenkes RI.

### 3.2 Kontribusi Terukur terhadap *Sustainable Development Goals* (SDGs)
Mengacu pada Agenda 2030 PBB (United Nations, 2015):
- **SDG 3 (Kesehatan yang Baik dan Kesejahteraan):** Target **3.3** (membantu deteksi dini efusi pleura terkait TB), Target **3.4** (menekan mortalitas dini penyakit tidak menular — kanker, jantung, ginjal — melalui skrining dini), dan Target **3.8** (mendukung keberlanjutan cakupan kesehatan semesta/JKN dengan menekan klaim stadium lanjut).
- **SDG 9 (Industri, Inovasi, dan Infrastruktur):** Target **9.5** (penguatan riset & inovasi teknologi kesehatan dalam negeri berbasis TinyML dan instrumentasi biomedis mandiri).
- **SDG 10 (Berkurangnya Kesenjangan):** Target **10.2 & 10.3** (mempersempit kesenjangan akses skrining diagnostik antara Jawa–Bali dan wilayah 3T tanpa ketergantungan infrastruktur MRI/CT).
- **SDG 17 (Kemitraan untuk Mencapai Tujuan):** Target **17.17** (kemitraan lintas sektor akademisi–komunitas penyintas YKPI/Lovepink–RS Pendidikan–pemerintah).

---

## 4. Landasan Matematis, Fisika EIT & Parameter Dielektrik

### 4.1 Masalah Inversi Calderón, Pemetaan DtN & *Complete Electrode Model* (CEM)
- **Admitivitas Kompleks:** Jaringan biologis pada frekuensi eksitasi $\omega = 2\pi f$ (10 kHz dan 100 kHz) dimodelkan melalui admitivitas kompleks $\gamma(\mathbf{x}, \omega) = \sigma(\mathbf{x}, \omega) + j\omega\varepsilon_0\varepsilon_r(\mathbf{x}, \omega)$, di mana $\sigma$ adalah konduktivitas listrik (S/m), $\varepsilon_r$ permitivitas relatif, dan $\varepsilon_0 = 8,854 \times 10^{-12}\text{ F/m}$ (Gabriel et al., 1996).
- **Pemetaan *Dirichlet-to-Neumann* (DtN) & Masalah Calderón:** Pengukuran tegangan batas $u|_{\partial\Omega}$ terhadap injeksi arus batas $g = \gamma \frac{\partial u}{\partial \nu}\big|_{\partial\Omega}$ mendefinisikan operator batas $\Lambda_\gamma$ (Calderón, 2006 [asli 1980]). Pada pendekatan analisis variabel kompleks (metode D-bar / Rumus Integral Cauchy; Mueller & Siltanen, 2012), singularitas distribusi $\gamma$ tercermin pada perilaku spektral data batas. Dalam implementasi komputasi ringan `EIT-Project`, karakteristik spektral ini dievaluasi melalui proksi fitur `F2_hankel_svd` (32 dimensi: matriks Hilbert–Hankel 8×9 + *matrix-pencil* $r=2$ + SVD matriks protokol 16×13; dinyatakan jujur **bukan** rekonstruksi D-bar CGO 3D penuh).
- ***Complete Electrode Model* (CEM):** Berbeda dari *Point Electrode Model* (PEM) yang mengabaikan ukuran elektroda dan efek *shunting*, CEM memodelkan impedansi kontak kulit–elektroda $z_l(\omega)$ dan kondisi batas integral arus per elektroda secara akurat (Somersalo et al., 1992).

### 4.2 Parameter Dielektrik Terverifikasi (10 kHz & 100 kHz)
- **9 Jaringan Sehat Terverifikasi Primer (Gabriel et al., 1996 / IFAC App. C):** `blood`, `bone_cancellous`, `bone_cortical`, `brain_grey_matter`, `brain_white_matter`, `csf`, `fat`, `muscle` (termasuk proksi `scalp`), dan `compact_skull` telah diekstrak ke `../eit_audit/stage3b_explore_fdeit/results/proposed_dielectric_params_verified.json` (belum dipromosikan ke `../configs/dielectric_params.json` yang 12 slot dual-frekuensinya masih `null`).
- **Darah Beku & Impedansi Kontak:** Darah segar (`0,700 S/m`) vs darah beku (`0,07942 S/m` @ 50 kHz; Yang et al., 2016, 2017a; `ε_r = 5000` masih `PARAMETRIC_PLACEHOLDER`); impedansi kontak kulit–elektroda kepala manusia $z_l(\omega)$ menurun tajam dari `420 − 430j Ω` (@ 10 kHz) menjadi `96 − 26j Ω` (@ 100 kHz) (Yang et al., 2017b).
- **Celah Terbuka (`NEEDS_MANUAL_CITATION_CHECK`):** Dispersi dual-frekuensi 10/100 kHz primer manusia untuk `glioblastoma` dan `vasogenic_edema` tetap dicatat secara transparan sebagai *parametric pathology bracket* hingga verifikasi tabel primer tuntas.

---

## 5. Sintesis SLR (PRISMA 2020) & Matriks Novelty (2021–2026)

### 5.1 Ringkasan Alur PRISMA 2020 (Eksekusi 27 Desember 2026)
- **Identifikasi:** **344 rekaman** (PubMed: `117`, OpenAlex: `144`, arXiv: `22`, Scopus AI Deep Research suplementer: `61` ter-parse / 62 entri).
- **Deduplikasi:** `42` duplikat dihapus → **`302` rekaman diskrining**.
- **Eksklusi Skrining Judul/Tahun/Topik:** `236` rekaman (`E1` pra-2021: 18; `E2` non-EIT: 90; `E3` industri/non-medis: 7; `E4` ICU/di luar cakupan: 121) → **`66` laporan dinilai kelayakan**.
- **Eksklusi Kelayakan:** `48` laporan (GPU berat: 19; komposit/robotik non-klinis: 11; tumpang tindih/ulasan: 12; parsial: 6) → **`18` studi SOTA inklusi final (2021–2026)** (detail lengkap di [`01_slr_protocol_and_screening.md`](01_slr_protocol_and_screening.md)).

### 5.2 Matriks Perbandingan *State-of-the-Art* & Posisi Novelty QUICK-EIT
*(Catatan integritas: studi di bawah ini menggunakan fantom, jumlah elektroda, dan metrik berbeda sehingga perbandingan bersifat **struktural/kapabilitas — tidak setara secara numerik langsung**).*

| Studi Terdahulu (2021–2026) | Portabel / *Embedded* MCU | Multi-Frekuensi / Kompleks | Array Modular (Sirkular + Planar) | Inferensi *Task-Oriented* / TinyML (<24 KiB) | Mitigasi *Electrode Shift* / *Mismatch* | Keterbatasan Utama vs QUICK-EIT |
|---|---|---|---|---|---|---|
| Zamora-Arellano et al. (2021, *Electronics*) | Ya (*embedded*) | Tidak (`tdEIT`) | Tidak (sirkular) | Tidak | Tidak | Fokus rekonstruksi citra standar; tanpa TinyML maupun mitigasi *jitter*. |
| Hu et al. (2022, *Sensors*) | Ya (*wearable* tekstil) | Tidak | Tidak (sabuk) | Tidak | Ya (*detachment*) | Menangani elektroda lepas, bukan inferensi TinyML *task-oriented* kompleks. |
| Ma et al. (2023, *Front. Neurol.*) | Parsial (klinis) | Ya (mfEIT) | Tidak (kranial) | Tidak | Tidak | Membuktikan potensi mfEIT intrakranial, belum portabel berbasis TinyML. |
| Wang et al. (2024, *IEEE TBioCAS*, *Flexi-EIT*) | Ya (elektroda aktif fleksibel) | Ya | Parsial (*reconfigurable*) | Tidak | Parsial (perangkat keras) | Unggul di *front-end* aktif, belum ada TinyML triase/peta lokasi langsung. |
| Li & Wang (2024, *IEEE TIM*) | Ya (*edge intelligence*) | Tidak | Tidak (planar/pelat) | Parsial (*edge*) | Tidak | Aplikasi deteksi kerusakan struktural non-medis; bukan domain kompleks medis. |
| Xu et al. (2024, *IEEE IROS*) & Duran et al. (2025, *IFAC JSC*) | Tidak | Tidak | Tidak | Tidak (PDAN/ANN berat) | **Ya** (*offset/displacement*) | Model kompensasi *electrode shift* masih berat untuk mikrokontroler. |
| Cortés et al. (2024, *Sensors*) & Ariwanto et al. (2024, *MethodsX*) | Ya (portabel) | Ya (mfEIT) | Parsial (payudara) | Tidak | Tidak | Rekonstruksi citra fantom payudara tanpa TinyML *on-device* atau mitigasi *jitter*. |
| Dong et al. (2025a *IEEE TIM*; 2025b *IEEE Sens. J.*) | Parsial (*cloud-edge*) | Tidak | Tidak | Parsial (Mamba-Wavelet) | Tidak | Masih bergantung kolaborasi *cloud* atau arsitektur rekonstruksi penuh. |
| Oguzhan & Istanbullu (2025, *PESM*) & Jeschke et al. (2025, *Sensors*) | Ya (*wearable*/planar) | Tidak | Parsial (planar / toraks) | Tidak | Ya (Jeschke: ML *displacement*) | Belum menggabungkan `fdEIT` simultan kompleks + TinyML <24 KiB. |
| Febrico & Basari (2026, *HardwareX*) | **Ya** (STM32 + AD5933) | Parsial (sapuan) | Ya (AFE modular) | Tidak | Tidak | Fokus perangkat keras *open-source*; belum ada analitik TinyML triase & supresi *jitter*. |
| Laganà et al. (2026, *Electronics*) & Yang et al. (2024, *Physiol. Meas.*) | Simulasi / *wearable* | Parsial | Tidak | Tidak | Tidak | Optimalisasi pola eksitasi (mendukung temuan `skip5_d6`), tanpa TinyML. |
| Ikuno & Kaneko (2026, *Sensors*) | **Ya** (hemat energi) | Tidak | Tidak | **Ya** (*task-oriented*) | Tidak | Pionir lokalisasi langsung tanpa citra penuh, belum memakai fitur kompleks/multimodal maupun mitigasi *jitter* `fdEIT`. |
| **QUICK-EIT (Usulan, 2027)** | **Ya** (target MCU kelas ESP32-S3/STM32) | **Ya** (`fdEIT` simultan 10/100 kHz kompleks) | **Ya** (sabuk sirkular 16-el + desain *patch* planar) | **Ya** (`CircCNN_tiny + TinyGN`: **5,65–5,83 KiB** est.) | **Ya** (kalibrasi $c_i$ + `fdEIT` simultan: **42–85×** supresi *jitter*) | Integrasi terpadu pertama; status saat ini validasi *in silico* 2D/3D + tangki/fantom nyata (MCU & AFE fisik tahap lanjutan). |

---

## 6. Rekap Lengkap Hasil Eksperimen & Validasi `EIT-Project`

Ringkasan angka terverifikasi langsung dari [`03_technical_sync_eit_project.md`](03_technical_sync_eit_project.md) (seluruh nilai telah dicek ke CSV/laporan di `../eit_audit/`):

1. **Audit Dataset Publik & Validasi Nyata (`TERBUKTI`):**
   - **218** slug Kaggle + **168** rekaman Zenodo/HF diaudit.
   - **Tangki Nolte (`14833292`):** *Zero-shot* `ext_bin_MLP32_16` (`int8`) meraih AUROC **`0,8910`** (`PLA` vs `mean(|noise|)`), **`0,9255`** (`Potato` vs `mean(|noise|)`), dan **`0,9327`** (`Potato` vs `mean(Re(noise))`) → rentang **`0,891–0,933`**; *in-domain* `Potato fdEIT raw (500−1 kHz)` meraih akurasi S8 **`92,2%`** (Q4 **`96,3%`**, median galat sudut **`2,62°`**, `PE/R` **`0,034`**).
   - **Saline Phantom 16-el (`eehernandez 1022.1`):** *Strided 5-fold* non-bocor meraih Q4 **`84,56%`**, S8 **`76,98%`** (`±1`: `93,24%`), median **`9,76°`**.
   - **KIT5 HeadPhantom (`24120439`):** Pola frontal `non-uniform` menembus tulang frontal **`1,8–1,9×`** lebih baik daripada `skip-1`.
   - **Gerak Manusia (`liuxx012`, 100 kHz):** Lantai derau gerak kaki CV **`0,91%`**, lengan **`2,90%`**.
2. **Pola Eksitasi (`TERBUKTI` 2D PEM/CEM & 3D FVM):**
   - `skip3_d4` (`192 ch`) mengungguli `adj_d1` (`208 ch`) pada kranial 2 lapis: sinyal tumor naik **`1,94×`**, galat sudut turun separuh (**`8,95°` vs `17,73°`**), akurasi S8 naik **`+20,5 pp`**, dan 20–32% lebih tahan distorsi sabuk.
   - `skip5_d6` menghasilkan magnitudo mentah `‖ΔU‖` **`5,5×`** lebih besar di kepala CEM 4 lapis dan tetap unggul **`2,17–2,64×`** di pusat otak MRI 3D.
3. **Arsitektur TinyML `CircCNN_tiny + TinyGN` (`ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`):**
   - Total Flash `int8`: **`5,65 KiB`** (`skip5_d6`, `5.788 B`, `17.580` MACs) atau **`5,83 KiB`** (`hybrid_full`, `5.968 B`, `25.196` MACs) — **<25% batas 24 KiB** dan >4× lebih ringan dari *baseline* MLP `int8` Stage 3A (**`23,5 KiB`**).
   - Performa (`60 dB`, 2D CEM 4 lapis): AUROC biner **`0,982`** (`skip5_d6`) / **`0,986`** (`hybrid_full`), penurunan kuantisasi **`≤ 0,0002`**, serta menghilangkan *shrinkage-to-center* (`PE/R` tumor **`0,054–0,072`**).
4. **Solusi *Jitter* Sabuk (`tdEIT` vs `fdEIT` Simultan 10/100 kHz):**
   - Pada `tdEIT`, *jitter* `±0,25°` memicu artefak **`1,05%–1,47%`** → wajib **sabuk semikaku berindeks tetap** + *pre-scan contact impedance check* + *baseline* per subjek.
   - Pada **`fdEIT` simultan 10/100 kHz** + kalibrasi kompleks per kanal $c_i$, artefak *jitter* ditekan **`84,9×`** (`flat_z`) / **`41,8×`** (`yang_z`), sedangkan akuisisi asinkron (`±0,50°`) memperburuk artefak menjadi **`2,924%`**.
5. **Validasi MRI 3D 6-Kompartemen (`WWU DUNEuro 3888381`, `3D_TDEIT_ONLY`):**
   - Penyebaran arus aksial 3D melemahkan sinyal **`14,1–19,9×`** untuk tumor `20 mm` (butuh SNR **`64,4–70,1 dB`** @ `0 dB` / **`74,4–80,1 dB`** @ `+10 dB`) dan **`20,6–88,9×`** untuk tumor `10 mm` kasar (`79,2–87,9 dB` @ `0 dB`).

---

## 7. Keterbatasan Jujur & Peta Jalan Teknis Lanjutan

1. **Batas 2D vs 3D:** Simulasi `fdEIT` kompleks dan evaluasi `CircCNN_tiny + TinyGN` saat ini masih pada irisan 2D (`h_z = 1 m`); **`fdEIT` 3D berstatus `NOT_YET_TESTED`**. Validasi 3D saat ini baru mencakup 1 subjek MRI (`4,0 mm` FVM, `tdEIT`).
2. **Batas Perangkat Keras & MCU:** Ukuran Flash (`5,65–5,83 KiB`), evaluasi `int8`, dan waktu inferensi masih berupa estimasi/simulasi CPU desktop; belum diukur pada MCU fisik. Audit *datasheet* AFE/MUX (`#4B`) belum dilakukan.
3. **Batas Parameter Dielektrik:** 12 slot dual-frekuensi di `configs/dielectric_params.json` masih `null` (menunggu promosi `Step 3B-1`); dispersi primer `glioblastoma` & `vasogenic_edema` manusia serta $\varepsilon_r$ darah beku masih berstatus *parametric bracket* / `NEEDS_MANUAL_CITATION_CHECK`.
4. **Batas Klinis & Etika:** Belum dilakukan uji pada subjek manusia (*Ethical Clearance* rumah sakit pendidikan dijadwalkan pada fase pasca-kompetisi).

---

## 8. Standar Keselamatan Elektromedis & Regulasi Alat Kesehatan

- **Keselamatan Elektrik (IEC 60601-1, Clause 8.7.3):** Untuk bagian terapan (*Applied Part*) Type B/BF pada frekuensi ≤1 kHz, batas *patient auxiliary current* adalah **≤100 μA** (*Normal Condition*) dan **≤500 μA** (*Single Fault Condition*). Pada frekuensi eksitasi EIT **10–100 kHz** (>1 kHz), standar mengizinkan penskalaan batas arus frekuensi tinggi (hingga 10 mA bergantung pembobotan jaringan ukur) selama komponen DC dan frekuensi rendah tetap ketat di bawah batas mikroampere guna mencegah stimulasi otot/fibrilasi ventrikel (IEC, 2020).
- **Regulasi Izin Edar Indonesia (Permenkes No. 62 Tahun 2017):** Perangkat elektromedis skrining aktif buatan dalam negeri wajib mengurus izin edar **Alat Kesehatan Dalam Negeri (AKD)** Kemenkes RI sesuai klasifikasi risiko AMDD (**Kelas B atau C** bergantung klaim klinis dan interaksi energi listrik), melampirkan uji keselamatan laboratorium, mutu, serta evaluasi klinis sebelum diedarkan ke Puskesmas/PSC 119 (Kemenkes RI, 2017).

---

## 9. Daftar Pustaka Induk (APA Style 7th Edition, A–Z, Terverifikasi)

1. Ariwanto, B., Ain, K., Rulaningtyas, R., Ukhrowiyah, N., Aisya, R., Basori, A. H., & Mansur, A. B. F. (2024). Multifrequency electrical impedance tomography (Mf-EIT) for the detection of breast cancer phantom anomalies. *MethodsX*, *14*, 103087. https://doi.org/10.1016/j.mex.2024.103087
2. Badan Penyelenggara Jaminan Sosial (BPJS) Kesehatan. (2025). *Laporan realisasi pembiayaan jaminan kesehatan nasional dan beban penyakit katastropik tahun 2025*. BPJS Kesehatan RI.
3. Calderón, A. P. (2006). On an inverse boundary value problem. *Computational and Applied Mathematics*, *25*(2–3), 133–138. https://doi.org/10.1590/s0101-82052006000200002
4. Cortés, J. C. G., Díaz-Carmona, J., Gutiérrez, A. I. B., Padilla-Medina, J. A., Alonso-Ramírez, A. A., Morales-Viscaya, J. A., Villegas-Saucillo, J. J., & Prado-Olivarez, J. (2024). Modular and portable system design for 3D imaging of breast tumors using electrical impedance tomography. *Sensors*, *24*(19), 6370. https://doi.org/10.3390/s24196370
5. Dong, Q., Wang, X., He, Q., & Xu, C. (2025a). A lightweight imaging reconstruction network for EIT based on Mamba-Wavelet fusion. *IEEE Sensors Journal*, *25*(20), 38460–38470. https://doi.org/10.1109/jsen.2025.3605985
6. Dong, Q., Wang, X., He, Q., & Xu, C. J. (2025b). A cloud-edge collaborative learning-based electrical impedance tomography method. *IEEE Transactions on Instrumentation and Measurement*, *74*, 1–9. https://doi.org/10.1109/tim.2025.3557103
7. Duran, G. C., Ueda, E. K., Sato, A. K., Martins, T. C., & Tsuzuki, M. S. (2025). Advancements in electrical impedance tomography: Addressing electrode displacement with artificial neural networks. *IFAC Journal of Systems and Control*, *34*, 100335. https://doi.org/10.1016/j.ifacsc.2025.100335
8. Febrico, J., & Basari, B. (2026). A portable, low-cost, and open-source electrical impedance tomography system with a modular analog front-end based on STM32 and AD5933. *HardwareX*, *28*, e00836. https://doi.org/10.1016/j.ohx.2026.e00836
9. Gabriel, S., Lau, R. W. M., & Gabriel, C. (1996). The dielectric properties of biological tissues: III. Parametric models for the dielectric spectrum of tissues. *Physics in Medicine and Biology*, *41*(11), 2271–2293. https://doi.org/10.1088/0031-9155/41/11/003
10. Giménez-Miranda, L., Scagliusi, S. F., Pérez-García, P., Olmo-Fernández, A., Huertas, G., Yúfera, A., & Medrano, F. J. (2024). Wearable devices based on bioimpedance test in heart failure: Clinical relevance: Systematic review. *Reviews in Cardiovascular Medicine*, *25*(9). https://doi.org/10.31083/j.rcm2509315
11. Gondhowiardjo, S. A., Hartanto, S., Wirawan, S., Jayalie, V. F., Astiti, I. A. P., Panigoro, S. S., Sekarutami, S. M., Rachman, A., & Bachtiar, A. (2021). Treatment delay of cancer patients in Indonesia: A reflection from a national referral hospital. *Medical Journal of Indonesia*, *30*(2), 129–137. https://doi.org/10.13181/mji.oa.204296
12. Hamilton, S., Hauptmann, A., Hänninen, A., Kolehmainen, V., Niskanen, J., Savolainen, T., & Toivanen, J. (2026). *Open electrical impedance tomography data from phantoms with moderate conductivity contrast for 2D and 3D reconstruction (KIT4 and KIT5)* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.24120439
13. Hernandez, E. E. (n.d.). *EIT signal reconstruction (eehernandez/eit-signal-reconstruction, versi 1022.1)* [Dataset]. Kaggle.
14. Hu, C., Lin, Z., Hu, S., Cheng, I., Huang, C., Li, Y., Li, C., & Lin, C. (2022). Compensation for electrode detachment in electrical impedance tomography with wearable textile electrodes. *Sensors*, *22*(24), 9575. https://doi.org/10.3390/s22249575
15. Hutajulu, S. H., Prabandari, Y. S., Bintoro, B. S., Wiranata, J. A., Widiastuti, M., Suryani, N. D., Saptari, R. G., Taroeno-Hariadi, K. W., Kurnianda, J., Purwanto, I., Hardianti, M. S., & Allsop, M. J. (2022). Delays in the presentation and diagnosis of women with breast cancer in Yogyakarta, Indonesia: A retrospective observational study. *PLoS ONE*, *17*(1), e0262468. https://doi.org/10.1371/journal.pone.0262468
16. Ikuno, T., & Kaneko, R. (2026). Task-oriented inference framework for lightweight and energy-efficient object localization in electrical impedance tomography. *Sensors*, *26*(8), 2570. https://doi.org/10.3390/s26082570
17. International Agency for Research on Cancer (IARC) / World Health Organization (WHO). (2024). *GLOBOCAN 2024: Indonesia & South-Eastern Asia cancer fact sheets*. Global Cancer Observatory. https://gco.iarc.who.int/media/globocan/factsheets/populations/360-indonesia-fact-sheet.pdf
18. International Electrotechnical Commission (IEC). (2020). *IEC 60601-1:2005+AMD1:2012+AMD2:2020 — Medical electrical equipment — Part 1: General requirements for basic safety and essential performance*. IEC.
19. Jeschke, J., Ivanenko, M., Smolik, W. T., Wanta, D., Midura, M., & Wroblewski, P. R. (2025). Machine learning-based image reconstruction in wearable CC-EIT of the thorax: Robustness to electrode displacement. *Sensors*, *25*(21), 6543. https://doi.org/10.3390/s25216543
20. Kementerian Kesehatan Republik Indonesia. (2017). *Peraturan Menteri Kesehatan Republik Indonesia Nomor 62 Tahun 2017 tentang Izin Edar Alat Kesehatan, Alat Kesehatan Diagnostik In Vitro, dan Perbekalan Kesehatan Rumah Tangga*. Berita Negara Republik Indonesia.
21. Kementerian Kesehatan Republik Indonesia. (2024). *Rencana Kanker Nasional (RKN) 2024–2034*. Kementerian Kesehatan RI. https://www.iccp-portal.org/sites/default/files/plans/Rencana_Kanker_Nasional_2024-2034.pdf
22. Kementerian Kesehatan Republik Indonesia (BKPK). (2024). *Survei Kesehatan Indonesia (SKI) 2023 dalam angka*. Badan Kebijakan Pembangunan Kesehatan, Kemenkes RI. https://www.badankebijakan.kemkes.go.id/ski-2023-dalam-angka/
23. Kementerian Kesehatan Republik Indonesia. (2025). *Laporan kegiatan pembinaan wilayah di bidang kesehatan tahun 2025*. Kementerian Kesehatan RI. https://binwil.kemkes.go.id/documents/LAPORAN%20BINWIL%20KEMENKES%20TAHUN%202025_OK.pdf
24. Knopf, E., Childers, L. T., Woodward, M., Gray, I. M., Childers, J. T., & Ahmad, S. (2026). Comprehensive overview of management and risk assessment of breast cancer-related lymphedema: A multidisciplinary approach. *Frontiers in Oncology*, *16*. https://doi.org/10.3389/fonc.2026.1796657
25. Laganà, F., Pellicanó, D., Pratticò, D., & Carlo, D. D. (2026). System-level optimization of electrode excitation strategies in 3D electrical impedance tomography. *Electronics*, *15*(6), 1159. https://doi.org/10.3390/electronics15061159
26. Li, D. M., & Wang, L. (2024). Development of a portable and low-cost data acquisition system with edge intelligence for electrical impedance tomography-based spatial damage detection. *IEEE Transactions on Instrumentation and Measurement*, *73*, 1–11. https://doi.org/10.1109/tim.2024.3470054
27. Liu, X. (n.d.). *Sport activity datasets: IMU and bio-impedance (liuxx012/sport-activity-datasets-imu-and-bio-impedance)* [Dataset]. Kaggle.
28. Ma, J., Guo, J., Li, Y., Wang, Z., Dong, Y., Ma, J., Zhu, Y. L., Wu, G., Liang, Y., & Shi, X. (2023). Exploratory study of a multifrequency EIT-based method for detecting intracranial abnormalities. *Frontiers in Neurology*, *14*, 1210991. https://doi.org/10.3389/fneur.2023.1210991
29. Mueller, J. L., & Siltanen, S. (2012). *Linear and nonlinear inverse problems with practical applications*. Society for Industrial and Applied Mathematics (SIAM). https://doi.org/10.1137/1.9781611972344
30. Nolte, T., Gudjons, L., & Hoog Antink, C. (2025). *A time-differential and a frequency-differential electrical impedance tomography dataset from tank experiments* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.14833292
31. Oguzhan, B., & Istanbullu, M. (2025). Design and validation of a multi-angle planar surface electrode system for electrical impedance tomography. *Physical and Engineering Sciences in Medicine*, *48*(3), 1439–1451. https://doi.org/10.1007/s13246-025-01597-z
32. Organisation for Economic Co-operation and Development (OECD). (2024). *Health at a Glance: Asia/Pacific 2024 — Medical technologies*. OECD Publishing. https://www.oecd.org/en/publications/health-at-a-glance-asia-pacific-2024_51fed7e9-en/full-report/medical-technologies_39f58008.html
33. Organisation for Economic Co-operation and Development (OECD). (2025). *Health at a Glance 2025: OECD indicators*. OECD Publishing. https://www.oecd.org/en/publications/health-at-a-glance-2025_15a55280-en/japan_319bfc39-en.html
34. Pei, Y. (n.d.). *Cole-Cole impedance spectra dataset (yutingpei/cole-dataset)* [Dataset]. Kaggle.
35. Perhimpunan Dokter Spesialis Kardiovaskular Indonesia (PERKI). (2024). *Pedoman tata laksana gagal jantung Indonesia*. Indonesian Journal of Cardiology.
36. Piastra, M. C., Schrader, S., Nüßing, A., Antonakakis, M., Medani, T., Wollbrink, A., Engwer, C., & Wolters, C. H. (2020). *The WWU DUNEuro reference data set for combined EEG/MEG source analysis* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.3888381
37. Ridner, S. H., Dietrich, M. S., Boyages, J., Koelmeyer, L., Elder, E., Hughes, T. M., French, J., Ngui, N., Hsu, J., Abramson, V. G., Moore, A., & Shah, C. (2022). A comparison of bioimpedance spectroscopy or tape measure triggered compression intervention in chronic breast cancer lymphedema prevention. *Lymphatic Research and Biology*, *20*(6), 618–628. https://doi.org/10.1089/lrb.2021.0084
38. Sinaga, E. S., Ahmad, R. A., & Hutajulu, S. H. (2017). Ketahanan hidup 5 tahun pada pasien kanker payudara. *Berita Kedokteran Masyarakat*, *33*(2), 67–72. https://doi.org/10.22146/bkm.10543
39. Somersalo, E., Cheney, M., & Isaacson, D. (1992). Existence and uniqueness for electrode models for electric current computed tomography. *SIAM Journal on Applied Mathematics*, *52*(4), 1023–1040. https://doi.org/10.1137/0152060
40. Tunataalt, T. (n.d.). *Breast tissue impedance measurements (tarktunataalt/breast-tissue-impedance-measurements)* [Dataset]. Kaggle.
41. United Nations (UN). (2015). *Transforming our world: The 2030 Agenda for Sustainable Development* (A/RES/70/1). United Nations.
42. Wang, C., Lu, W., Huang, J., Guo, Q., Zhou, T., Zhao, J., & Li, Y. (2024). Flexi-EIT: A flexible and reconfigurable active electrode electrical impedance tomography system. *IEEE Transactions on Biomedical Circuits and Systems*, *18*(1), 89–99. https://doi.org/10.1109/tbcas.2023.3307500
43. World Health Organization (WHO). (2025). *Global tuberculosis report 2025*. World Health Organization. https://www.who.int/teams/global-programme-on-tuberculosis-and-lung-health/tb-reports/global-tuberculosis-report-2025/tb-disease-burden/1-1-tb-incidence
44. Xu, G., Chen, H., Yang, X., Ma, G., & Wang, X. (2024). Pseudo-domain adversarial networks with electrical impedance tomography for electrode offset error. *IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 7020–7026. https://doi.org/10.1109/iros58592.2024.10801895
45. Yang, L. J., Liu, W., Chen, R., Zhang, G., Li, W., Fu, F., & Dong, X. (2017a). In vivo bioimpedance spectroscopy characterization of healthy, hemorrhagic and ischemic rabbit brain within 10 Hz–1 MHz. *Sensors*, *17*(4), 791. https://doi.org/10.3390/s17040791
46. Yang, L. J., Zhang, G., Song, J., Dai, M., Xu, C., Dong, X., & Fu, F. (2016). Ex-vivo characterization of bioimpedance spectroscopy of normal, ischemic and hemorrhagic rabbit brain tissue at frequencies from 10 Hz to 1 MHz. *Sensors*, *16*(11), 1942. https://doi.org/10.3390/s16111942
47. Yang, L., Dai, M., Xu, C., Zhang, G., Li, W., Fu, F., Shi, X., & Dong, X. (2017b). The frequency spectral properties of electrode-skin contact impedance on human head and its frequency-dependent effects on frequency-difference EIT in stroke detection from 10Hz to 1MHz. *PLoS ONE*, *12*(1), e0170563. https://doi.org/10.1371/journal.pone.0170563
48. Yang, L., Gao, Z., Wang, C., Wang, H., Dai, J., Liu, Y., Qin, Y., Dai, M., Cao, X., & Zhao, Z. (2024). Evaluation of adjacent and opposite current injection patterns for a wearable chest electrical impedance tomography system. *Physiological Measurement*, *45*(2), 025004. https://doi.org/10.1088/1361-6579/ad2215
49. Youssef Baby, L., Bedran, R. S., Doumit, A., El Hassan, R. H., & Maalouf, N. (2024). Past, present, and future of electrical impedance tomography and myography for medical applications: A scoping review. *Frontiers in Bioengineering and Biotechnology*, *12*. https://doi.org/10.3389/fbioe.2024.1486789
50. Zamora-Arellano, F., López-Bonilla, O. R., García-Guerrero, E. E., Tiznado, J. E. O., Inzunza-González, E., Lopez-Mancilla, D., & Tlelo-Cuautle, E. (2021). Development of a portable, reliable and low-cost electrical impedance tomography system using an embedded system. *Electronics*, *10*(1), 15. https://doi.org/10.3390/electronics10010015
