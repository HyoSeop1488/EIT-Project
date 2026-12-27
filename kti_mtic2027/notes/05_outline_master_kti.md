# 05 — Outline Master KTI MTIC 2027 (QUICK-EIT)

**Acuan Format:** `bahan/MEKANISME PENULISAN KTI.pdf` & `bahan/TEMPLATE KTI MTIC 2027.pdf` (A4, Times New Roman 12 pt, spasi 1,5 [Abstrak spasi 1], margin 3 cm semua sisi, APA Style 7th Edition, Turnitin ≤ 20%).  
**Sumber Kebenaran Tunggal:** [`MASTER_KNOWLEDGE_BASE.md`](MASTER_KNOWLEDGE_BASE.md) | [`01_slr_protocol_and_screening.md`](01_slr_protocol_and_screening.md) | [`02_literature_bank_apa7.md`](02_literature_bank_apa7.md) | [`03_technical_sync_eit_project.md`](03_technical_sync_eit_project.md).

---

## Bagian Awal (Halaman Romawi Kecil: i, ii, iii, ...)
- **Cover:** Menggunakan template resmi panitia MTIC 2027 (Subtema 01: Perangkat Medis & Instrumentasi Biomedis).
- **Lembar Pengesahan:** Identitas tim & Dosen Pendamping + tanda tangan basah. *(Data tim: TBD).*
- **Lembar Pernyataan Orisinalitas:** Materai Rp10.000, format HIMA Prodi Teknik Komputer Telkom University Kampus Surabaya.
- **Kata Pengantar:** Maksimal 1 halaman.
- **Daftar Isi, Daftar Gambar, Daftar Tabel, Daftar Lampiran.**
- **ABSTRAK & ABSTRACT:** Bahasa Indonesia di atas, Bahasa Inggris di bawah; masing-masing 1 paragraf, maks. **250 kata**, spasi 1, **3–5 kata kunci**, judul di atas 14 pt *bold* kapital rata tengah. *(Ditulis terakhir setelah Bab I–V rampung).*

---

## BAB I — PENDAHULUAN *(PIC: Penulis KTI)*

### 1.1 Latar Belakang
- **Paragraf 1 (Krisis Keterlambatan & Fiskal JKN):** Lonjakan klaim 7 penyakit katastropik BPJS >2× dalam 3 tahun (Rp24,10 T [2022] → Rp37,28 T [2024] → **Rp50,28 T [2025; 59,94 juta kasus]**; Jantung Rp17,35 T, Ginjal Rp13,38 T, Kanker Rp10,31 T, Stroke Rp7,21 T = 96% anggaran).
- **Paragraf 2 (Beban Tumor Padat Stadium Lanjut):** GLOBOCAN 2024 Indonesia (**474.083** kasus baru, **283.299** kematian, MIR 59,8%; payudara 93.236 kasus, paru 53.323 kematian/MIR 91,2%); **~70%** pasien kanker prioritas datang Stadium III–IV (RKN 2024–2034; kohort paru 82,5%–98,0%; STS RSUD Dr. Soetomo >50%); kesintasan 5 tahun payudara **51,07%** (Sinaga et al., 2017) vs 84%–89,5% AS/Australia; biaya melonjak **2,09×** (USD 29.724 → USD 62.108) & proyeksi 2035 **Rp94,67–108,24 T**.
- **Paragraf 3 (Beban Penumpukan Cairan & Bukti Bioimpedansi):** Gagal jantung klinis RI >5% (PERKI 2024; ~90% rawat inap AHF dipicu kongesti; *readmission* 29%–44,4%; *wearable* bioimpedansi beri *lead time* 6,5–11,5 hari, spesifisitas 89,1% [Giménez-Miranda et al., 2024]); TB RI #2 dunia (1,09 juta kasus, 125.000 kematian/thn [WHO, 2025]); BCRL 16,6%–21,9% (>50% pasca-ALND) dengan bukti **PREVENT RCT** bioimpedansi menekan limfedema kronis **19,2% → 7,9% (−59%, *p* = 0,016)** (Ridner et al., 2022).
- **Paragraf 4 (Akar Masalah — Kesenjangan Infrastruktur & Antrean):** Rasio RI **1,11–2,0 MRI & 4 CT/1 juta** (8–10× di bawah OECD 51 unit; Jepang 184 unit [OECD, 2025]); **0% MRI/CT di 10.268 Puskesmas** & 23.770 FKTP; ~59% kab/kota belum punya CT 64-slice (Kemenkes RI, 2025); RSCM **86%** *treatment delay* (median 120 hari; **47%** keterlambatan sistem akibat antrean radiologi [Gondhowiardjo et al., 2021]); RSUP Dr. Sardjito median **7 bulan** (25 bulan St. IV; tunda ≥1 bulan naikkan risiko St. III–IV **3,03×** [Hutajulu et al., 2022]).
- **Paragraf 5 (Celah Riset & Tawaran QUICK-EIT):** Keterbatasan EIT konvensional (*ill-posed*, berat, rentan pergeseran elektroda [Youssef Baby et al., 2024]); celah hasil SLR 2021–2026 (belum ada integrasi EIT portabel multimodal + analisis variabel kompleks + TinyML <24 KiB + mitigasi *jitter*); usulan paradigma **"stetoskop bioelektrik" portabel (*task-oriented triage*)** QUICK-EIT.
- **Tabel/Gambar Bab I:** *Tabel 1.1* Ringkasan Beban Ganda Klinis–Ekonomi & Kesenjangan Pencitraan Indonesia.

### 1.2 Rumusan Masalah
1. Bagaimana merancang arsitektur skrining dan pemetaan lokasi dini anomali jaringan berbasis EIT portabel multimodal (analisis variabel kompleks `fdEIT` 10/100 kHz dan TinyML) yang beroperasi dalam batas memori mikrokontroler (<24 KiB)?
2. Bagaimana pola eksitasi elektroda dan kalibrasi kompleks per kanal dapat memitigasi atenuasi jaringan berlapis serta artefak pergeseran elektroda (*belt jitter*) secara kuantitatif?
3. Bagaimana performa deteksi anomali biner dan lokalisasi kasar (4 kuadran / 8 sektor) model TinyML pada simulasi 2D CEM, validasi MRI 3D 6-kompartemen, serta data tangki/fantom nyata?
4. Bagaimana strategi kemitraan bertahap, kelayakan regulasi, dan proyeksi dampak kesehatan–ekonomi–SDGs dari implementasi QUICK-EIT di Indonesia?

### 1.3 Tujuan Penulisan
*(Disusun 1-to-1 menjawab keempat Rumusan Masalah di atas.)*

### 1.4 Manfaat Penulisan
- Manfaat Klinis & Masyarakat (skrining dini non-invasif, bebas radiasi, percepatan triase rujukan).
- Manfaat Ekonomi & Kebijakan Kesehatan (efisiensi klaim katastropik JKN & Transformasi Layanan Primer).
- Manfaat Ilmiah & Teknologi (arsitektur *physics-informed TinyML* <6 KiB & mitigasi *jitter* `fdEIT` simultan).

### 1.5 Batasan Masalah dan Ruang Lingkup MVP
- Menyatakan secara transparan ruang lingkup teruji (*in silico* 2D PEM/CEM, MRI 3D `tdEIT`, validasi dataset tangki/fantom nyata untuk deteksi biner + 4 kuadran / 8 sektor pada sabuk sirkular 16 elektroda) vs tahap lanjutan (klasifikasi subtipe patologi penuh, *patch* planar 4×4, pengukuran MCU fisik, audit AFE `#4B`, `fdEIT` 3D, dan uji klinis subjek manusia).

---

## BAB II — KAJIAN PUSTAKA *(PIC: Penulis KTI + Sinkron Fisika `EIT-Project`)*

### 2.1 Bioimpedansi Jaringan, Parameter Dielektrik, dan Prinsip EIT
- Admitivitas kompleks $\gamma(\omega) = \sigma(\omega) + j\omega\varepsilon_0\varepsilon_r(\omega)$ pada pita 10–100 kHz ($\alpha/\beta$-dispersi).
- Model dielektrik Cole–Cole 9 jaringan sehat (Gabriel et al., 1996), kontras darah segar vs darah beku (Yang et al., 2016, 2017a), impedansi kontak kepala manusia $z_l(\omega)$ (Yang et al., 2017b), serta celah dispersi patologi GBM/edema.
- *Complete Electrode Model* (CEM; Somersalo et al., 1992) vs *Point Electrode Model* (PEM).

### 2.2 Analisis Variabel Kompleks dan Pemetaan *Dirichlet-to-Neumann* (DtN)
- Masalah inversi Calderón (2006 [1980]) dan operator DtN $\Lambda_\gamma$.
- Analisis singularitas domain kompleks / D-bar & Rumus Integral Cauchy (Mueller & Siltanen, 2012) serta proksi spektral ringan `F2_hankel_svd` (32d) dan *frequency-difference* EIT (`fdEIT`) simultan 10/100 kHz.

### 2.3 TinyML dan Inferensi Berorientasi Tugas (*Task-Oriented Inference*)
- Paradigma *task-oriented inference* tanpa rekonstruksi citra penuh (Ikuno & Kaneko, 2026).
- Konvolusi melingkar 1D berbasis *excitation-relative ordering* (`CircCNN_tiny`), kompresi SVD Gauss–Newton Tikhonov (`TinyGN`), dan kuantisasi simetris `int8` (<24 KiB Flash).

### 2.4 Penelitian Terdahulu yang Relevan *(Judul Subbab Wajib Template MTIC 2027)*
- Sintesis tematik 18 studi SOTA hasil SLR PRISMA 2020 (2021–2026) pada 5 pilar: (1) Perangkat keras EIT portabel/*embedded* (Zamora-Arellano 2021; Wang 2024 *Flexi-EIT*; Cortés 2024; Febrico & Basari 2026), (2) *Edge intelligence*/TinyML/*task-oriented* (Li & Wang 2024; Dong 2025a, 2025b; Ikuno & Kaneko 2026), (3) Mitigasi pergeseran/pelepasan elektroda (Hu 2022; Xu 2024; Duran 2025; Jeschke 2025), (4) Multi-frekuensi & pola eksitasi (Ma 2023; Yang 2024; Ariwanto 2025; Laganà 2026), dan (5) Array planar & tinjauan klinis (Oguzhan & Istanbullu 2025; Youssef Baby 2024).
- **Tabel 2.1:** Matriks Perbandingan *State-of-the-Art* & Posisi Kebaruan (*Novelty*) QUICK-EIT (dengan catatan jujur perbandingan struktural/tidak setara secara numerik lintas dataset).

---

## BAB III — METODE PENELITIAN *(PIC: Sinkron Penuh `EIT-Project` + Protokol SLR Penulis KTI)*

### 3.1 Pendekatan dan Tahapan Penelitian
- Pendekatan *research & development* (R&D) komputasional dan instrumentasi biomedis dalam 4 tahap terpadu.
- **Gambar 3.1:** Diagram Alir 4 Tahap Penelitian QUICK-EIT.

### 3.2 Tahap 1: Studi Literatur Sistematis (PRISMA 2020)
- Protokol ringkas: 3 basis data API publik (PubMed, OpenAlex, arXiv) + ekspor suplementer Scopus AI (27 Des 2026), kriteria inklusi 2021–2026, dan alur rekonsiliasi (`344 → 42 duplikat → 302 skrining → 66 kelayakan → 18 SOTA inklusi`). *(Diagram PRISMA rinci di Gambar 3.2 / Lampiran 1).*

### 3.3 Tahap 2: Pemodelan Fisika 2D/3D, Pola Eksitasi, dan Kalibrasi `fdEIT` Simultan
- Geometri sabuk 16 elektroda (`22,5°`), perbandingan pola eksitasi (`adj_d1` 208 ch, `skip3_d4` 192 ch, `skip5_d6` 192 ch, `hybrid_full` 400 ch, `opp_unique` 96 ch).
- Pemodelan CEM 2D 4-lapis elips (`reciprocity 6,94×10⁻¹⁵`), kalibrasi kompleks per kanal $c_i$ pada `fdEIT` simultan 10/100 kHz, dan validasi FVM 3D `4,0 mm` pada kepala MRI 6-kompartemen WWU DUNEuro (`3888381`; Piastra et al., 2020).

### 3.4 Tahap 3: Audit Dataset Publik dan Pengembangan Model TinyML
- Audit sistematis **218** dataset Kaggle + **168** rekaman Zenodo/HF (`Nolte 14833292`, `KIT4/KIT5 24120439`, `eehernandez 1022.1`, `liuxx012`, `tarktunataalt`, `yutingpei`) dengan split non-bocor (*mesh-independent* `n_layer=8 → 10`, *GroupKFold* blok/posisi).
- Arsitektur *baseline* MLP `int8` Stage 3A (`23,5 KiB`) vs duet `CircCNN_tiny + TinyGN` (SVD terkompresi, `rel-order`), metrik evaluasi (AUROC, akurasi Q4/S8, median galat sudut, `PE/R`, estimasi Flash/MACs).

### 3.5 Tahap 4: Rancangan Arsitektur Sistem, Keselamatan, Regulasi, dan Strategi Mitra
- Blok arsitektur *stetoskop bioelektrik* (target MCU ESP32-S3 / STM32 Cortex-M4, modul sabuk sirkular + desain modular *patch* planar, *pre-scan contact impedance check*, antarmuka indikator anomali + peta 4 kuadran/8 sektor).
- Acuan standar keselamatan **IEC 60601-1** (Clause 8.7.3) dan klasifikasi risiko **AKD Permenkes No. 62 Tahun 2017**, serta kerangka evaluasi 4 segmen mitra Indonesia.

---

## BAB IV — HASIL DAN PEMBAHASAN *(PIC: Sinkron `EIT-Project` [4.1–4.3, 4.5] + Penulis KTI [4.4])*

### 4.1 Hasil Audit Dataset Publik dan Validasi Data Tangki/Fantom Nyata
- Hasil Tangki Nolte (`14833292`): *zero-shot* `int8` AUROC **`0,891–0,933`** (`PLA: 0,8910`, `Potato |noise|: 0,9255`, `Potato Re: 0,9327`); *in-domain* `Potato fdEIT` S8 **`92,2%`**, median **`2,62°`**, `PE/R` **`0,034`**.
- Hasil Saline Phantom (`eehernandez 1022.1`): Q4 **`84,56%`**, S8 **`76,98%`** (`±1`: `93,24%`), median **`9,76°`**.
- Hasil KIT5 (`24120439`) penetrasi tulang frontal **`1,8–1,9×`** dan lantai derau gerak manusia (`liuxx012`) CV kaki **`0,91%`** / lengan **`2,90%`**.
- **Tabel 4.1:** Rekap Validasi Dataset Tangki & Fantom Nyata.

### 4.2 Optimalisasi Pola Eksitasi dan Mitigasi Artefak Pergeseran Elektroda
- Keunggulan `skip3_d4`/`skip5_d6` atas `adj_d1` (sinyal tumor `+1,94×`, galat sudut `8,95° vs 17,73°`, S8 `+20,5 pp`, tahan distorsi sabuk `20–32%`; `5,5×` raw `‖ΔU‖` di CEM 4-lapis).
- Temuan fisika kritis: tembok *jitter* `tdEIT` (`±0,25°` → artefak `1,05%–1,47%`, mewajibkan sabuk semikaku + *baseline* per subjek) vs terobosan **`fdEIT` simultan 10/100 kHz + kalibrasi $c_i$** yang menekan artefak *jitter* **`41,8–84,9×`** (serta bahaya akuisisi asinkron `2,924%`).
- **Gambar 4.1:** Perbandingan Artefak *Jitter* `tdEIT` vs `fdEIT` Simultan & Asinkron (diambil dari plot `eit_audit/stage3b_explore_fdeit/plots/`).

### 4.3 Performa Arsitektur TinyML (`CircCNN_tiny + TinyGN`) dan Validasi Redaman MRI 3D
- Komparasi *baseline* MLP `int8` (`23,5 KiB`) vs `CircCNN_tiny + TinyGN` (**`5,65 KiB`** `skip5_d6` / **`5,83 KiB`** `hybrid_full`, <25% batas 24 KiB, AUROC `0,982–0,986` @ 60 dB, `ΔAUROC ≤ 0,0002`, `PE/R` tumor `0,054–0,072`).
- Kejujuran fisika 2D vs 3D (`WWU DUNEuro 3888381`): penyebaran arus aksial 3D melemahkan sinyal **`14,1–19,9×`** (tumor `20 mm` butuh SNR **`64,4–70,1 dB`** @ 0 dB / **`74,4–80,1 dB`** @ +10 dB) dan **`20,6–88,9×`** (tumor `10 mm` kasar).
- **Tabel 4.2:** Perbandingan Performa & Jejak Memori TinyML (`fp32` vs `int8_sim`).

### 4.4 Analisis Dampak Kesehatan–Ekonomi, Strategi Mitra, dan Kontribusi SDGs
- Evaluasi 4 segmen mitra & penguncian *Beachhead Community* (**YKPI / Lovepink** + **RS Pendidikan**) → Fase 2 (**Klub Prolanis & Posyandu Lansia**) → Fase 3 (**10.268 Puskesmas & PSC 119** pasca-IEC 60601-1 & izin edar AKD).
- Proyeksi dampak efisiensi biaya (menahan progresi kanker payudara St. I → St. IV 2,09× & mencegah limfedema kronis −59%) dan pemetaan target **SDGs 3 (3.3, 3.4, 3.8), 9 (9.5), 10 (10.2, 10.3), dan 17 (17.17)**.
- **Tabel 4.3:** Matriks Evaluasi 4 Segmen Mitra & Peta Jalan Hilirisasi 2027–2029+.

### 4.5 Keterbatasan Penelitian dan Mitigasi Risiko Teknis
- Pernyataan jujur & terukur atas 4 batasan: (1) estimasi/simulasi `int8` CPU desktop vs MCU fisik, (2) audit AFE `#4B` belum dilakukan, (3) `fdEIT` 3D `NOT_YET_TESTED`, (4) parameter dispersi GBM/edema manusia `NEEDS_MANUAL_CITATION_CHECK` & uji klinis manusia pasca-kompetisi.

---

## BAB V — PENUTUP *(PIC: Penulis KTI)*

### 5.1 Kesimpulan
- 4 poin simpulan padat yang menjawab 1-to-1 Rumusan Masalah (1.2) dengan angka terverifikasi dan jujur terhadap batasan simulasi.

### 5.2 Saran dan Implikasi Kebijakan
- **Saran Teknis:** Promosi `Step 3B-1`, audit *datasheet* AFE (`#4B`), simulasi `fdEIT` 3D non-Hermitian, verifikasi primer dispersi GBM/edema, dan *benchmark* fisik di ESP32-S3 / STM32 Cortex-M4.
- **Implikasi Kebijakan:** Kolaborasi pengurusan *Ethical Clearance* di RS Pendidikan, fasilitasi uji keselamatan IEC 60601-1 & izin edar AKD Kemenkes RI, serta integrasi skrining bioelektrik portabel ke jejaring Transformasi Layanan Primer.

---

## Bagian Akhir
- **DAFTAR PUSTAKA:** Format **APA Style 7th Edition**, urut A–Z, hanya memuat referensi yang benar-benar disitasi di dalam teks (ditarik dari 50 referensi terverifikasi di `MASTER_KNOWLEDGE_BASE.md`).
- **LAMPIRAN:**
  - *Lampiran 1:* Diagram Alur & Log Pencarian SLR PRISMA 2020.
  - *Lampiran 2:* Blok Diagram Arsitektur Perangkat Keras & Alur Inferensi `CircCNN_tiny + TinyGN`.
  - *Lampiran 3:* Tabel Parameter Dielektrik Terverifikasi (10/100 kHz) & Batasan Celah Literatur.
  - *Lampiran 4:* *Business Model Canvas* / Peta Jalan Hilirisasi 3 Fase QUICK-EIT.
