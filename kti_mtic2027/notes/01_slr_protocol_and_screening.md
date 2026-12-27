# 01 — Protokol SLR (PRISMA 2020) & Log Skrining Literatur QUICK-EIT

Dokumen ini merekam protokol *Systematic Literature Review* (SLR) berbasis **PRISMA 2020** secara *reproducible* untuk memetakan *state-of-the-art* (2021–2026) dan membuktikan celah riset (*novelty*) **QUICK-EIT**. Seluruh angka pencarian berasal dari kueri API langsung pada **27 Desember 2026** (bukan angka rekaan).

---

## 1. Pertanyaan Riset & Ruang Lingkup (Kerangka PICO-Engineering)
- **Population / Problem (P):** Anomali jaringan biologis (massa padat/tumor & akumulasi cairan/edema/efusi/limfedema) di lingkungan layanan primer/sumber daya terbatas yang tidak memiliki akses MRI/CT.
- **Intervention (I):** Sistem *Electrical Impedance Tomography* (EIT) portabel/*wearable*, eksitasi multi-frekuensi/kompleks, array elektroda modular (sirkular/planar), inferensi *task-oriented*/TinyML pada mikrokontroler, dan mitigasi pergeseran elektroda.
- **Comparison (C):** Rekonstruksi citra EIT konvensional berat (berbasis PC/GPU), EIT frekuensi tunggal (`tdEIT`), atau pola eksitasi standar (*adjacent*).
- **Outcome (O):** Deteksi anomali langsung (*anomaly alert*), lokalisasi spasial sederhana (*coarse localization*), ketahanan terhadap *electrode shift/detachment*, dan efisiensi memori/energi (*Flash/MACs/latency*).

**Pertanyaan Riset (RQ):**
1. **RQ1:** Bagaimana perkembangan sistem EIT portabel/tertanam (*embedded*/TinyML) untuk skrining atau lokalisasi anomali jaringan secara *real-time* (2021–2026)?
2. **RQ2:** Metode apa yang paling efektif dalam memitigasi pergeseran/pelepasan elektroda (*electrode shift/offset/detachment*) dan ketidakcocokan *analog front-end* (AFE) pada perangkat EIT portabel?
3. **RQ3:** Apakah telah ada sistem terpadu yang menggabungkan EIT portabel multimodal, analisis domain kompleks/multi-frekuensi, dan TinyML di mikrokontroler untuk peringatan anomali langsung dan pemetaan lokasi sederhana sekaligus memitigasi pergeseran elektroda?

---

## 2. Strategi Pencarian Multi-Database (Tanggal Eksekusi: 27 Desember 2026)

| Sumber / Basis Data | Kueri Boolean / Strategi Pencarian | Rentang Tahun | Total Temuan (*Retrieved*) |
|---|---|---:|---:|
| **PubMed** (E-utilities API) | `("electrical impedance tomography"[Title/Abstract]) AND (portable[Title/Abstract] OR wearable[Title/Abstract] OR embedded[Title/Abstract] OR microcontroller[Title/Abstract] OR TinyML[Title/Abstract] OR "edge"[Title/Abstract] OR "electrode displacement"[Title/Abstract] OR "electrode shift"[Title/Abstract] OR "electrode offset"[Title/Abstract] OR "task-oriented"[Title/Abstract] OR "multi-frequency"[Title/Abstract] OR multifrequency[Title/Abstract])` | 2021–2026 | **117** (100% ditarik) |
| **OpenAlex** (REST API, 3 kueri terarah, *top-50* artikel/kueri unik) | Q1: `"electrical impedance tomography" AND (portable OR wearable OR embedded OR microcontroller OR TinyML)`<br>Q2: `"electrical impedance tomography" AND ("electrode displacement" OR "electrode shift" OR "electrode offset")`<br>Q3: `"electrical impedance tomography" AND ("task-oriented" OR "edge intelligence" OR "anomaly detection")` | 2021–2026 | **144** (unik dari 3 kueri) |
| **arXiv** (Atom API, *preprint*) | `all:"electrical impedance tomography" AND (all:portable OR all:wearable OR all:TinyML OR all:embedded OR all:microcontroller OR all:"electrode displacement" OR all:"electrode shift" OR all:"electrode offset" OR all:"task-oriented" OR all:multifrequency OR all:"multi-frequency")` | 2021–2026 | **22** (dari 39 semua tahun) |
| **Scopus AI Deep Research** (*supplementary export*, 25 Des 2026) | Korpus referensi terindeks Scopus pada topik integrasi *Portable EIT + Complex-Domain Singularity Analysis + TinyML + Electrode Shift Mitigation* (`bahan/Scopus AI Deep Research 2026-12-25.pdf`) | 2006–2026 | **61** ter-parse (*62 entri di PDF*) |
| **Total Diidentifikasi** | Gabungan 3 basis data + 1 sumber suplementer | — | **344** |

---

## 3. Kriteria Inklusi & Eksklusi

- **Kriteria Inklusi (I):**
  - **I1:** Dipublikasikan tahun **2021–2026** (teori klasik 1980–2020 seperti Calderón 1980, Somersalo 1992, Gabriel 1996c dipisahkan sebagai *Foundational Theory & Dielectric References*, tidak masuk hitungan SOTA).
  - **I2:** Berfokus pada EIT atau bioimpedansi tomografis dengan minimal satu pilar inti: (a) perangkat keras portabel/*embedded*, (b) *edge intelligence*/TinyML/*task-oriented inference*, (c) mitigasi *electrode shift/offset/detachment*, (d) eksitasi multi-frekuensi/kompleks atau optimalisasi pola injeksi, atau (e) array elektroda fleksibel/sirkular/planar.
  - **I3:** Memiliki DOI/identitas bibliografi terverifikasi (*peer-reviewed journal/conference*).
- **Kriteria Eksklusi (E):**
  - **E1:** Terbit sebelum 2021 (dipisahkan ke pustaka fondasi bila relevan).
  - **E2:** Non-EIT / di luar topik (mis. prakiraan beban gardu 110 kV Kazakhstan, *wearable* COVID-19 non-EIT, semikonduktor lansia umum, *telehealth* ulkus kulit).
  - **E3:** Aplikasi industri/geofisika murni (aliran multifase pipa, beton/semen, tanah/*borehole*, kulit robotik taktil) tanpa kontribusi *edge intelligence* atau mitigasi *electrode offset* yang dapat ditransfer.
  - **E4:** Fokus tunggal ventilasi mekanis ICU/titrasi PEEP/ARDS atau rekonstruksi citra *deep learning* berat berbasis GPU tanpa aspek portabilitas, efisiensi *edge*, *task-oriented triage*, atau ketahanan elektroda.

---

## 4. Rekonsiliasi Hitungan Diagram Alur PRISMA 2020

```mermaid
flowchart TD
    A["Identifikasi: 344 rekaman<br/>(PubMed: 117 | OpenAlex: 144 | arXiv: 22 | Scopus AI: 61)"] --> B["Hapus duplikat (DOI & judul): 42 rekaman"]
    B --> C["Rekaman diskrining (judul/tahun/topik): 302 rekaman"]
    C --> D["Dieksklusi tahap skrining: 236 rekaman<br/>(E1 pra-2021: 18 | E2 non-EIT: 90 | E3 industri/non-medis: 7 | E4 ICU/di luar cakupan: 121)"]
    C --> E["Lolos skrining judul / dinilai kelayakan: 66 laporan"]
    E --> F["Dieksklusi tahap kelayakan: 48 laporan<br/>(rekonstruksi GPU berat: 19 | komposit/elektrolit/robotik non-klinis: 11 | cakupan tumpang tindih/ulasan sekunder: 12 | konferensi/preprint parsial: 6)"]
    E --> G["Studi SOTA Inklusi Final (2021-2026): 18 studi"]
```

*(Catatan transparansi metodologis sesuai prinsip PRISMA 2020: penyaringan kelayakan dilakukan oleh satu penelaah dibantu skrip deterministik untuk penapisan awal judul/DOI; keterbatasan single-reviewer ini dicatat secara terbuka. Seluruh 18 studi inklusi final telah diverifikasi metadata dan DOI-nya pada `02_literature_bank_apa7.md`.)*

---

## 5. Daftar 18 Studi SOTA Inklusi Final (2021–2026) Berdasarkan 5 Pilar

1. **Pilar 1 — Perangkat Keras EIT Portabel / *Embedded* / Modular (4 studi):**
   - Zamora-Arellano et al. (2021, *Electronics*)
   - Wang et al. (2024, *IEEE TBioCAS* — *Flexi-EIT*)
   - Open-source modular portable EIT (2026, *HardwareX*, DOI `10.1016/j.ohx.2026.e00836`)
   - Modular 3D portable breast tumor EIT (2024, *Sensors*, DOI `10.3390/s24196370`)
2. **Pilar 2 — *Edge Intelligence*, TinyML & Inferensi *Task-Oriented* (4 studi):**
   - Ikuno & Kaneko (2026, *Sensors*, DOI `10.3390/s26082570`)
   - Li & Wang (2024, *IEEE TIM*, DOI `10.1109/tim.2024.3470054`)
   - Dong et al. (2025, *IEEE TIM* — *Cloud-Edge Collaborative EIT*)
   - Dong et al. (2025, *IEEE Sensors Journal* — *Mamba-Wavelet Lightweight EIT*)
3. **Pilar 3 — Mitigasi Pergeseran & Pelepasan Elektroda (4 studi):**
   - Xu et al. (2024, *IEEE IROS* — *PDAN*)
   - Duran et al. (2025, *IFAC Journal of Systems and Control*, DOI `10.1016/j.ifacsc.2025.100335`)
   - Robustness to electrode displacement in wearable CC-EIT (2025, *Sensors*, DOI `10.3390/s25216543`)
   - Compensation for electrode detachment in wearable textile EIT (2022, *Sensors*, DOI `10.3390/s22249575`)
4. **Pilar 4 — EIT Multi-Frekuensi / Kompleks & Optimalisasi Pola Eksitasi (4 studi):**
   - Multifrequency EIT for intracranial abnormalities (2023, *Frontiers in Neurology*, DOI `10.3389/fneur.2023.1210991`)
   - Multifrequency EIT for breast cancer phantom (2025, *MethodsX*, DOI `10.1016/j.mex.2024.103087`)
   - System-level optimization of excitation strategies in 3D EIT (2026, *Electronics*, DOI `10.3390/electronics15061159`)
   - Evaluation of adjacent vs opposite patterns for wearable chest EIT (2024, *Physiological Measurement*, DOI `10.1088/1361-6579/ad2215`)
5. **Pilar 5 — Array Planar & Tinjauan Klinis EIT Medis (2 studi):**
   - Multi-angle planar surface electrode system for EIT (2025, *Phys. Eng. Sci. Med.*, DOI `10.1007/s13246-025-01597-z`)
   - Youssef Baby et al. (2024, *Frontiers in Bioengineering and Biotechnology*, DOI `10.3389/fbioe.2024.1486789`)
