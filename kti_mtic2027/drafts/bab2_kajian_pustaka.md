# BAB II
# KAJIAN PUSTAKA

## 2.1 Bioimpedansi Jaringan, Parameter Dielektrik, dan Prinsip *Electrical Impedance Tomography*

*Electrical Impedance Tomography* (EIT) adalah metode non-invasif bebas radiasi yang mendeteksi perubahan sifat listrik internal tubuh melalui injeksi arus bolak-balik beramplitudo rendah dan pengukuran tegangan pada elektroda permukaan (Youssef Baby et al., 2024). Pada frekuensi sudut $\omega = 2\pi f$, sifat bioelektrik jaringan dinyatakan oleh admitivitas kompleks:

$$\gamma(\mathbf{x}, \omega) = \sigma(\mathbf{x}, \omega) + j\omega\varepsilon_0\varepsilon_r(\mathbf{x}, \omega)$$

dengan $\sigma$ adalah konduktivitas listrik (S/m), $\varepsilon_r$ permitivitas relatif, dan $\varepsilon_0 = 8{,}854 \times 10^{-12}\text{ F/m}$ (Gabriel et al., 1996). Pada pita 10–100 kHz ($\alpha/\beta$-dispersi), membran sel berlaku sebagai kapasitor: arus 10 kHz dominan mengalir lewat ruang ekstraseluler, sedangkan arus 100 kHz mulai menembus ruang intraseluler sehingga kontras struktur seluler dan akumulasi cairan dapat dibedakan.

Profil konduktivitas sembilan jaringan sehat primer berdasarkan model Cole–Cole (Gabriel et al., 1996), kontras darah segar ($0{,}700\text{ S/m}$) terhadap darah beku ($0{,}07942\text{ S/m}$ pada 50 kHz; Yang et al., 2016, 2017a), serta penurunan tajam impedansi kontak kulit–elektroda kepala manusia $z_l(\omega)$ dari $420 - 430j\ \Omega$ (10 kHz) menjadi $96 - 26j\ \Omega$ (100 kHz; Yang et al., 2017b) disajikan secara visual pada Gambar 2.1. Terlihat jelas efek perisai resistif tulang tengkorak ($\sim 0{,}02\text{ S/m}$) dan penurunan impedansi kontak sekitar enam kali lipat yang menuntut kalibrasi antarkanal. Secara transparan, dispersi primer 10/100 kHz jaringan manusia untuk *glioblastoma* dan *vasogenic edema* masih menjadi celah literatur terbuka sehingga pada tahap ini dimodelkan sebagai rentang parametrik.

![Gambar 2.1 Spektrum konduktivitas jaringan 10 vs 100 kHz dan dispersi impedansi kontak kepala manusia](../figures/fig2_1_dispersi_dielektrik_kontak.png)

**Gambar 2.1** *(a) Perbandingan konduktivitas listrik sembilan jaringan sehat (10 vs 100 kHz) serta darah beku (50 kHz) dan (b) penurunan impedansi kontak kulit–elektroda kepala manusia $z_l(\omega)$ dari 10 kHz ke 100 kHz.*  
*Sumber: Gabriel et al. (1996); Yang et al. (2016, 2017a, 2017b).*

Untuk memodelkan antarmuka kulit–elektroda secara realistis, QUICK-EIT mengacu pada *Complete Electrode Model* (CEM; Somersalo et al., 1992) yang memperhitungkan luas elektroda, efek pirau arus (*shunting*), dan impedansi kontak $z_l(\omega)$, melampaui penyederhanaan *Point Electrode Model* (PEM). Pada sisi akuisisi, mode *time-difference* (`tdEIT`, satu frekuensi) membutuhkan referensi *baseline* per subjek dan rentan terhadap pergeseran elektroda, sedangkan *frequency-difference* (`fdEIT`, 10 dan 100 kHz simultan) memanfaatkan kontras dispersi dalam satu bingkai waktu yang sama sehingga mampu meredam artefak geometri apabila ketidaksesuaian kanal telah dikalibrasi (Yang et al., 2017b).

---

## 2.2 Analisis Variabel Kompleks dan Pemetaan *Dirichlet-to-Neumann* (DtN)

Secara matematis, persoalan EIT dirumuskan melalui masalah nilai batas inversi Calderón (2006 [asli 1980]) pada domain $\Omega$:

$$\nabla \cdot \big(\gamma(\mathbf{x}, \omega)\,\nabla u(\mathbf{x})\big) = 0 \quad \text{di dalam } \Omega$$

Hubungan tegangan batas $u|_{\partial\Omega}$ terhadap rapat arus normal $g = \gamma \frac{\partial u}{\partial \nu}\big|_{\partial\Omega}$ membentuk operator *Dirichlet-to-Neumann* (DtN), $\Lambda_\gamma$. Masalah ini bersifat sangat *ill-posed* dan non-linear, sehingga rekonstruksi citra penuh mudah terdistorsi oleh derau maupun pergeseran elektroda (Mueller & Siltanen, 2012; Youssef Baby et al., 2024).

Pendekatan analisis variabel kompleks—seperti metode *D-bar* dan Rumus Integral Cauchy—menjaga informasi riil (konduktif) dan imajiner (fase/kapasitif) secara utuh untuk mengekstrak singularitas internal dari data batas (Mueller & Siltanen, 2012). Pada QUICK-EIT, gagasan tersebut diterjemahkan secara ringan agar layak di mikrokontroler melalui dua mekanisme:
1. **Kalibrasi Kompleks Per Kanal ($c_i \in \mathbb{C}$):** Memperlakukan tegangan `fdEIT` 10/100 kHz sebagai besaran kompleks $U(\omega) \in \mathbb{C}$ guna menghapus perbedaan penguatan (*gain*) dan fase *analog front-end* (AFE), mempertahankan tanda fase patologis, serta menekan artefak *jitter* sabuk.
2. **Proksi Fitur Spektral Hankel–SVD (`F2_hankel_svd`):** Mengekstrak 32 fitur spektral ringan dari dekomposisi nilai singular matriks Hilbert–Hankel sebagai pembanding representasi batas kompleks—dinyatakan jujur sebagai proksi spektral ringan, bukan rekonstruksi *D-bar* tiga dimensi penuh.

---

## 2.3 *TinyML* dan Inferensi Berorientasi Tugas (*Task-Oriented Inference*)

Untuk skrining lini pertama di luar rumah sakit, pengguna membutuhkan dua jawaban cepat—status anomali dan sektor lokasi—bukan citra piksel resolusi tinggi yang boros komputasi. Paradigma inferensi berorientasi tugas (*task-oriented inference*) memetakan sinyal batas secara langsung ke keputusan skrining dan lokalisasi tanpa rekonstruksi citra penuh, sehingga memangkas kebutuhan energi dan memori (Ikuno & Kaneko, 2026).

Agar model *TinyML* beroperasi mandiri (*offline*) di mikrokontroler berdaya rendah (kelas ESP32-S3 / STM32 Cortex-M4) di bawah batas 24 KiB, QUICK-EIT menggabungkan tiga prinsip desain:
1. **Konvolusi Melingkar Ekuivarian (`CircCNN_tiny`):** Pengurutan kanal relatif terhadap pasangan elektroda eksitasi (*excitation-relative ordering*) menjadikan rotasi sabuk 16 elektroda ekuivalen dengan pergeseran melingkar, memangkas jumlah parameter jauh di bawah *multilayer perceptron* standar.
2. **Proyeksi Fisika Terkompresi (`TinyGN`):** Operator Gauss–Newton Tikhonov linier yang dikompresi dengan SVD mencegah bias penyusutan lokasi ke pusat (*shrinkage-to-center*) ketika sinyal anomali lemah.
3. **Kuantisasi Simetris `int8`:** Mengompresi bobot `fp32` ke 8-bit hingga empat kali lebih hemat memori dengan kehilangan akurasi minimal.

---

## 2.4 Penelitian Terdahulu yang Relevan

Penelusuran literatur sistematis PRISMA 2020 (2021–2026) menyaring 344 rekaman dari PubMed, OpenAlex, arXiv, dan Scopus AI menjadi 18 studi *state-of-the-art* (17 sistem eksperimental dan 1 *scoping review*) yang terbagi dalam lima pilar:
- **Perangkat keras portabel/*embedded*:** Zamora-Arellano et al. (2021), *Flexi-EIT* elektroda aktif (Wang et al., 2024), EIT payudara 3D portabel (Cortés et al., 2024), serta purwarupa *open-source* STM32–AD5933 (Febrico & Basari, 2026) membuktikan kelayakan perangkat keras murah, tetapi belum menyertakan *TinyML* triase maupun penekan *jitter*.
- ***Edge intelligence* & *task-oriented*:** Li dan Wang (2024) menerapkan *edge* EIT untuk deteksi kerusakan material non-medis; Dong et al. (2025a, 2025b) mengembangkan *Mamba-Wavelet* dan kolaborasi *cloud-edge* untuk rekonstruksi citra; sedangkan Ikuno dan Kaneko (2026) memelopori inferensi *task-oriented* hemat energi, tetapi masih pada domain skalar tunggal tanpa `fdEIT` kompleks maupun mitigasi *jitter*.
- **Mitigasi pergeseran/pelepasan elektroda:** Hu et al. (2022) menangani pelepasan elektroda tekstil, sementara Xu et al. (2024), Duran et al. (2025), dan Jeschke et al. (2025) mengompensasi pergeseran elektroda dengan jaringan saraf tiruan yang masih berat bagi MCU.
- **Multi-frekuensi & pola eksitasi:** Ma et al. (2023) dan Ariwanto et al. (2025) memvalidasi potensi mfEIT kranial dan fantom payudara, sementara Yang et al. (2024) dan Laganà et al. (2026) mengoptimalkan pola injeksi arus untuk penetrasi pusat domain, namun belum dipadukan dengan *TinyML*.
- ***Array* planar & tinjauan klinis:** Oguzhan dan Istanbullu (2025) mengembangkan *array* permukaan planar multisudut, sementara Youssef Baby et al. (2024) menegaskan perlunya solusi terpadu atas portabilitas, artefak elektroda, efisiensi *real-time*, dan transparansi batas fisika.

Pergeseran paradigma QUICK-EIT beserta pemetaan celah integrasi kelima pilar tersebut divisualisasikan pada Gambar 2.2 dan dirinci pada Tabel 2.1. Mengingat setiap studi memakai fantom, jumlah elektroda, dan metrik berbeda, perbandingan bersifat **struktural/kapabilitas dan tidak setara secara numerik langsung**.

![Gambar 2.2 Pergeseran paradigma QUICK-EIT dan cakupan lima pilar SOTA 2021-2026](../figures/fig2_2_paradigma_quickeit_dan_sota.png)

**Gambar 2.2** *(a) Perbandingan alur EIT konvensional terhadap paradigma "stetoskop bioelektrik" QUICK-EIT dan (b) cakupan lima pilar kapabilitas pada 17 studi sistem SOTA EIT (2021–2026) yang menunjukkan celah integrasi 0/17.*  
*Sumber: Sintesis SLR PRISMA 2020 QUICK-EIT (2026).*

**Tabel 2.1** Matriks Perbandingan *State-of-the-Art* (2021–2026) dan Posisi Kebaruan QUICK-EIT

| Studi Terdahulu (2021–2026) | Portabel / MCU | Multi-Frek / Kompleks | *Array* Modular | *TinyML* (<24 KiB) | Mitigasi *Shift* | Keterbatasan Utama vs QUICK-EIT |
|---|---|---|---|---|---|---|
| Zamora-Arellano et al. (2021) | Ya | Tidak | Tidak | Tidak | Tidak | Rekonstruksi citra standar; tanpa *TinyML* & mitigasi *jitter*. |
| Hu et al. (2022) | Ya | Tidak | Tidak | Tidak | Ya (*detach*) | Fokus elektroda lepas, bukan `fdEIT` kompleks atau *TinyML*. |
| Ma et al. (2023) | Parsial | Ya (mfEIT) | Tidak | Tidak | Tidak | Potensi mfEIT intrakranial, belum portabel berbasis *TinyML*. |
| Wang et al. (2024) (*Flexi-EIT*) | Ya | Ya | Parsial | Tidak | Parsial | Unggul di *front-end* aktif, belum ada *TinyML* triase langsung. |
| Li & Wang (2024) | Ya | Tidak | Tidak | Parsial | Tidak | Aplikasi deteksi kerusakan pelat non-medis; domain skalar. |
| Xu et al. (2024); Duran et al. (2025) | Tidak | Tidak | Tidak | Tidak | Ya | Kompensasi *electrode shift* berbasis PDAN/ANN berat. |
| Cortés et al. (2024); Ariwanto et al. (2025) | Ya | Ya (mfEIT) | Parsial | Tidak | Tidak | Rekonstruksi fantom payudara tanpa *TinyML* & mitigasi *jitter*. |
| Dong et al. (2025a, 2025b) | Parsial | Tidak | Tidak | Parsial | Tidak | Bergantung kolaborasi *cloud* atau rekonstruksi citra penuh. |
| Oguzhan & Istanbullu (2025); Jeschke et al. (2025) | Ya | Tidak | Parsial | Tidak | Ya (Jeschke) | Belum memadukan `fdEIT` simultan kompleks + *TinyML* <24 KiB. |
| Febrico & Basari (2026) | Ya | Parsial | Ya | Tidak | Tidak | Perangkat keras *open-source* STM32, belum ada analitik *TinyML*. |
| Yang et al. (2024); Laganà et al. (2026) | Parsial | Parsial | Tidak | Tidak | Tidak | Optimalisasi pola eksitasi tanpa inferensi *TinyML* *on-device*. |
| Ikuno & Kaneko (2026) | Ya | Tidak | Tidak | Ya | Tidak | Pionir *task-oriented*, belum kompleks/multimodal & mitigasi *jitter*. |
| **QUICK-EIT (Usulan, 2027)** | **Ya** (target ESP32-S3/STM32) | **Ya** (`fdEIT` 10/100 kHz) | **Ya** (sabuk + *patch*) | **Ya** (est. **5,65–5,83 KiB**) | **Ya** ($c_i$: **41,8–84,9×**) | Integrasi 5 pilar pertama; status saat ini validasi *in silico* 2D/3D + tangki/fantom nyata (uji MCU & AFE fisik tahap lanjutan). |

Secara ringkas, Gambar 2.2 dan Tabel 2.1 membuktikan bahwa **0 dari 17 studi sistem SOTA (2021–2026)** menggabungkan kelima pilar tersebut secara terpadu. Celah integrasi inilah yang menjadi dasar metodologi perancangan QUICK-EIT pada Bab III.
