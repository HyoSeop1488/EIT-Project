# BAB III
# METODE PENELITIAN

## 3.1 Pendekatan dan Tahapan Penelitian

Penelitian ini menggunakan pendekatan *research and development* (R&D) komputasional dan instrumentasi biomedis yang dilaksanakan dalam empat tahap berurutan dan saling terverifikasi (Gambar 3.1). Seluruh pengembangan algoritma, pemodelan fisika, dan evaluasi *TinyML* disinkronkan secara langsung dengan repositori kode tim untuk menjamin keterulangan (*reproducibility*) serta transparansi batas purwarupa.

```mermaid
flowchart LR
    T1["Tahap 1: SLR PRISMA 2020<br/>344 rekaman → 18 studi SOTA<br/>(Pemetaan celah & novelty)"]
    T2["Tahap 2: Fisika 2D/3D & fdEIT<br/>Pola eksitasi, CEM 4-lapis,<br/>kalibrasi c_i, MRI 3D FVM"]
    T3["Tahap 3: Audit Data & TinyML<br/>218 Kaggle + 168 Zenodo/HF,<br/>CircCNN_tiny + TinyGN (int8)"]
    T4["Tahap 4: Sistem, Regulasi & Mitra<br/>Arsitektur MCU, IEC 60601-1,<br/>AKD, & Peta Jalan 3 Fase"]
    T1 --> T2 --> T3 --> T4
```

**Gambar 3.1** *Diagram alir empat tahap penelitian dan pengembangan QUICK-EIT.*

---

## 3.2 Tahap 1: Studi Literatur Sistematis (PRISMA 2020)

Penelusuran literatur sistematis dilakukan pada 27 Desember 2026 mengikuti protokol PRISMA 2020 untuk memetakan *state-of-the-art* periode 2021–2026 pada lima pilar kapabilitas EIT portabel. Pencarian mencakup tiga basis data API publik—**PubMed** (`117` rekaman), **OpenAlex** (`144` rekaman unik dari tiga kueri terarah), dan **arXiv** (`22` *preprint*)—ditambah ekspor suplementer **Scopus AI** (`61` rekaman ter-parse), menghasilkan total **344 rekaman**.

Kriteria inklusi menetapkan publikasi tahun 2021–2026 ber-DOI terverifikasi yang membahas minimal satu pilar inti QUICK-EIT, sementara studi pra-2021 dipisahkan sebagai pustaka fondasi teori/dielektrik. Eksklusi menyaring artikel non-EIT, aplikasi industri murni tanpa kontribusi *edge*/*shift*, fokus tunggal ventilasi ICU, serta model rekonstruksi GPU berat. Setelah penghapusan `42` duplikat, `302` rekaman diskrining, `66` laporan dinilai kelayakan, dan **`18` studi SOTA** ditetapkan masuk sintesis akhir (Gambar 3.2). Secara transparan, skrining kelayakan dilakukan oleh satu penelaah dibantu skrip deterministik untuk penapisan awal judul dan DOI.

```mermaid
flowchart TD
    A["Identifikasi: 344 rekaman<br/>(PubMed 117 | OpenAlex 144 | arXiv 22 | Scopus AI 61)"]
    B["Hapus duplikat (DOI & judul): 42 rekaman"]
    C["Skrining judul/tahun/topik: 302 rekaman"]
    D["Eksklusi skrining: 236 rekaman<br/>(Pra-2021: 18 | Non-EIT: 90 | Industri: 7 | ICU/luar cakupan: 121)"]
    E["Penilaian kelayakan: 66 laporan"]
    F["Eksklusi kelayakan: 48 laporan<br/>(GPU berat: 19 | Non-klinis: 11 | Tumpang tindih/ulasan: 12 | Parsial: 6)"]
    G["Studi SOTA Inklusi Final (2021–2026): 18 studi"]
    A --> B --> C
    C --> D
    C --> E
    E --> F
    E --> G
```

**Gambar 3.2** *Diagram alir seleksi literatur sistematis berbasis protokol PRISMA 2020.*

---

## 3.3 Tahap 2: Pemodelan Fisika 2D/3D, Pola Eksitasi, dan Kalibrasi `fdEIT` Simultan

Pemodelan fisika dirancang secara bertingkat dari domain dua dimensi menuju validasi anatomi tiga dimensi untuk mengukur sensitivitas lesi dalam, ketahanan terhadap pergeseran elektroda (*belt jitter*), dan redaman arus aksial:

1. **Geometri Sensor & Pola Eksitasi:** Konfigurasi uji utama menggunakan sabuk sirkular 16 elektroda dengan spasi sudut seragam $22{,}5^\circ$. Lima pola injeksi arus dan pengukuran tegangan dibandingkan secara sistematis (Tabel 3.1).
2. **Model 2D CEM 4-Lapis & Kalibrasi Kompleks `fdEIT`:** Domain kepala dimodelkan sebagai elips 4-lapis (*scalp*, tengkorak kompak, CSF, otak; rasio sumbu $a/b = 1{,}18$) menggunakan *Complete Electrode Model* (Somersalo et al., 1992) dengan verifikasi resiprositas numerik $6{,}94 \times 10^{-15}$. Pada mode `fdEIT` simultan 10 kHz dan 100 kHz, impedansi kontak $z_l(\omega)$ (Yang et al., 2017b) dan perbedaan penguatan/fase *analog front-end* (AFE) dikoreksi menggunakan faktor kalibrasi kompleks per kanal $c_i \in \mathbb{C}$, lalu diuji terhadap gangguan *belt jitter* ($\pm 0{,}25^\circ$ hingga $\pm 0{,}50^\circ$) baik pada akuisisi simultan maupun asinkron.
3. **Validasi Redaman Arus MRI 3D:** Untuk menguji batas fisika penyebaran arus ke sumbu aksial ($z$), simulasi *Finite Volume Method* (FVM) resolusi $4{,}0\text{ mm}$ dijalankan pada model kepala MRI 6-kompartemen WWU DUNEuro (`885.214` simpul, `5,33 juta` tetrahedra, `60.222` voksel aktif, tinggi elektroda $h_z = 16\text{ mm}$, resiprositas $5{,}82 \times 10^{-10}$; Piastra et al., 2020) untuk tumor berdiameter `10 mm` dan `20 mm` pada mode `tdEIT`.

**Tabel 3.1** Konfigurasi Lima Pola Eksitasi 16 Elektroda yang Dievaluasi

| Pola Eksitasi | Jarak Pasangan Injeksi | Jumlah Kanal | Karakteristik Utama |
|---|---|---:|---|
| `adj_d1` (*Adjacent*) | Bersebelahan ($d = 1$) | 208 | Standar konvensional; sensitif di tepi, lemah menembus tengkorak. |
| `skip3_d4` | Lompat 3 elektroda ($d = 4$) | 192 | Keseimbangan penetrasi dalam dan ketahanan distorsi sabuk. |
| `skip5_d6` | Lompat 5 elektroda ($d = 6$) | 192 | Penetrasi pusat otak tinggi pada kepala berlapis dan MRI 3D. |
| `hybrid_full` | Gabungan `adj_d1` + `skip5_d6` | 400 | Cakupan sensitivitas tepi sekaligus pusat domain. |
| `opp_unique` (*Opposite*) | Berhadapan ($d = 8$) | 96 | Arus menembus pusat domain dengan jumlah kanal paling ringkas. |

---

## 3.4 Tahap 3: Audit Dataset Publik dan Pengembangan Model *TinyML*

Untuk mencegah bias simulasi semata, dilakukan audit sistematis terhadap **218 dataset Kaggle** dan **168 rekaman Zenodo/Hugging Face**. Enam dataset publik terpilih dimanfaatkan sesuai peran validasinya (Tabel 3.2) dengan protokol pemisahan data anti-kebocoran (*leakage-free*): pemisahan berbasis *mesh* independen (`n_layer = 8` untuk latih → `n_layer = 10` untuk uji) pada simulasi, serta validasi silang *GroupKFold* berbasis posisi/blok pada data tangki dan fantom nyata.

**Tabel 3.2** Daftar Dataset Publik Terkurasi dan Perannya dalam Validasi QUICK-EIT

| Dataset Publik | Sumber / ID | Peran Validasi |
|---|---|---|
| **Tangki Nolte** (16-el; 1 & 500 kHz) | Nolte et al. (2025) / Zenodo `14833292` | Uji transfer *zero-shot* `int8` dan lokalisasi `fdEIT` data tangki nyata. |
| **Saline Phantom 16-el** (`722` blok bersih) | Hernandez (n.d.) / Kaggle `1022.1` | Evaluasi lokalisasi 4 kuadran & 8 sektor (*strided 5-fold* non-bocor). |
| **KIT4 / KIT5 HeadPhantom** (16 & 32-el) | Hamilton et al. (2026) / Zenodo `24120439` | Uji atenuasi tengkorak 3D nyata dan repeatabilitas pengukuran. |
| **Gerak Manusia 100 kHz** | Liu (n.d.) / Kaggle `liuxx012` | Kalibrasi lantai derau gerak nyata pada kaki dan lengan manusia. |
| **Breast Tissue & Cole-Cole Spectra** | Tunataalt (n.d.); Pei (n.d.) | Proksi klasifikasi jaringan payudara dan tolok ukur *denoising* Hankel–SVD. |
| **WWU DUNEuro MRI 3D** (6 kompartemen) | Piastra et al. (2020) / Zenodo `3888381` | Validasi redaman arus aksial 3D terhadap model 2D. |

Pada pengembangan *TinyML*, arsitektur *baseline* Stage 3A berupa `MLP(32,16)` biner dan `MLP(64,32)` sektor-8 (`int8`, total `23,5 KiB`) dibandingkan dengan arsitektur usulan **`CircCNN_tiny + TinyGN`** yang menggabungkan: (1) pengurutan kanal relatif eksitasi (*excitation-relative ordering*) agar rotasi sabuk bersifat ekuivarian, (2) konvolusi melingkar 1D ringan (`CircCNN_tiny`), (3) cabang inversi Gauss–Newton Tikhonov terkompresi SVD (`TinyGN`) guna mencegah *shrinkage-to-center*, serta (4) kuantisasi simetris `int8`. Kinerja diukur melalui **AUROC** (deteksi biner), akurasi **4 kuadran (Q4)** dan **8 sektor (S8)**, median galat sudut (derajat), galat posisi ternormalisasi (**PE/R**), serta estimasi ukuran *Flash* (KiB) dan operasi **MACs/frame** (dicatat transparan sebagai estimasi/simulasi CPU desktop, belum pengukuran MCU fisik).

---

## 3.5 Tahap 4: Rancangan Arsitektur Sistem, Keselamatan, Regulasi, dan Strategi Mitra

Rancangan perangkat keras dan implementasi QUICK-EIT disusun untuk menjembatani hasil komputasi menuju purwarupa lapangan yang aman dan sesuai regulasi:

1. **Arsitektur "Stetoskop Bioelektrik" Modular:** Sistem menargetkan mikrokontroler kelas **ESP32-S3** atau **STM32 Cortex-M4** (anggaran bobot model <24 KiB), terhubung ke modul injeksi arus dual-frekuensi 10/100 kHz, multiplekser 16 kanal, pemeriksaan impedansi kontak pra-pindai (*pre-scan contact impedance check*), serta dua antarmuka sensor modular: **sabuk sirkular 16 elektroda semikaku berindeks tetap** (fokus uji MVP ekstremitas/kranial) dan rancangan lanjutan ***patch* planar 4×4** (jaringan superfisial). Keluaran perangkat dibatasi pada indikator status anomali biner dan peta lokasi 4 kuadran / 8 sektor.
2. **Standar Keselamatan & Regulasi Alkes:** Desain arus injeksi mengacu pada **IEC 60601-1** Klausul 8.7.3 (*patient auxiliary current* ≤100 μA kondisi normal dan ≤500 μA kondisi gangguan tunggal pada ≤1 kHz, dengan pembobotan frekuensi tinggi 10–100 kHz selama komponen DC/frekuensi rendah terjaga ketat; IEC, 2020). Untuk komersialisasi dan adopsi Puskesmas, jalur izin edar **Alat Kesehatan Dalam Negeri (AKD)** disiapkan sesuai **Permenkes No. 62 Tahun 2017** (klasifikasi risiko Kelas B/C; Kementerian Kesehatan RI, 2017).
3. **Kerangka Evaluasi Mitra:** Strategi adopsi disusun melalui evaluasi empat segmen mitra kesehatan Indonesia (komunitas penyintas kanker, RS pendidikan, Klub Prolanis/Posyandu, serta Puskesmas/PSC 119) berdasarkan kelayakan geometri anatomi, kesiapan regulasi, dan dampak ekonomi JKN–SDGs.
