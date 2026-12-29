# PROGRESS.md — Log Progres & Pengetahuan QUICK-EIT KTI (MTIC 2027)

## 1. Current Snapshot (Updated 2026-12-27)
- **Lokasi Folder KTI:** `kti_mtic2027/` di dalam repo `HyoSeop1488/EIT-Project` (`origin main`)
- **Sinkronisasi Repo Teknis:** `../eit_audit/progress.md` & `../README.md` (`HEAD` dasar teknis: `db1b743`; eksplorasi: `0a5e530`)
- **Fase Aktif:** Fase 3 — Penulisan Draf per Bab (**Draf Bab I, Bab II, & Bab III selesai**; siap lanjut ke **Bab IV — Hasil dan Pembahasan**).
- **Dokumen Induk Utama:** [`notes/MASTER_KNOWLEDGE_BASE.md`](MASTER_KNOWLEDGE_BASE.md) (50 referensi APA 7th, **34/34 DOI terverifikasi `0 unresolved`**).

## 2. Completed Milestones
- **2026-12-27:** Clone `HyoSeop1488/EIT-Project`, penyatuan `kti_mtic2027/` dengan `.gitignore` lokal, import skill `literature-review`, dan penetapan `RESEARCH_RULES.md` (aturan hemat token + pathway auto-push GitHub).
- **2026-12-27 (Tahap 1 — PRISMA 2020 Real):** Pencarian multi-database *reproducible* (`PubMed: 117`, `OpenAlex: 144`, `arXiv: 22`, `Scopus AI suplementer: 61` → total `344`, `42` duplikat, `302` diskrining, `66` dinilai kelayakan, **`18` studi SOTA inklusi final 2021–2026**) → [`notes/01_slr_protocol_and_screening.md`](01_slr_protocol_and_screening.md).
- **2026-12-27 (Tahap 2 — Bank Literatur APA 7th):** Kurasi 4 keranjang literatur (A: klinis/ekonomi/mitra tanpa sumber informal Quora/Scribd; B: 18 studi SOTA 2021–2026; C: teori Calderón/CEM/D-bar + dielektrik Gabriel 1996c/Yang 2016–2017 + 7 dataset publik; D: IEC 60601-1, Permenkes 62/2017 AKD, SDGs) → [`notes/02_literature_bank_apa7.md`](02_literature_bank_apa7.md). Verifikasi `verify_citations.py`: **34/34 DOI terdaftar, 0 unresolved** (3 DOI Zenodo diverifikasi langsung via Zenodo REST API).
- **2026-12-27 (Tahap 3 — Audit Teknis `EIT-Project`):** Verifikasi langsung seluruh metrik terhadap `../eit_audit/` (termasuk klarifikasi Nolte *zero-shot* `0,8910–0,9327`, `CircCNN_tiny + TinyGN` `5,65–5,83 KiB` estimasi, `fdEIT` simultan `41,8–84,9×` supresi *jitter*, FVM 3D `64,4–70,1 dB`) → [`notes/03_technical_sync_eit_project.md`](03_technical_sync_eit_project.md).
- **2026-12-27 (Tahap 4–5 — Kompilasi Induk):** Penyatuan seluruh pengetahuan, Matriks Novelty, hasil eksperimen, batasan jujur, standar/regulasi, dan 50 referensi APA 7th A–Z ke dalam 1 dokumen induk → [`notes/MASTER_KNOWLEDGE_BASE.md`](MASTER_KNOWLEDGE_BASE.md).

## 3. Open Gaps (Tersisa untuk Tahap Berikutnya)
1. Peninjauan pengguna atas `notes/MASTER_KNOWLEDGE_BASE.md` sebelum mulai menyusun Outline KTI & draf Bab I–V.
2. Celah literatur terbuka yang dicatat jujur: tabel dispersi dual-frekuensi 10/100 kHz manusia untuk `glioblastoma` & `vasogenic_edema` (`NEEDS_MANUAL_CITATION_CHECK`) dan audit datasheet AFE/MCU fisik (`#4B`, `NOT_YET_TESTED`).
3. Data administratif tim (Cover, Lembar Pengesahan, NIDN Dosen Pendamping) & konfirmasi kecil ke panitia soal penamaan file (`MTIC2026_...` vs `MTIC2027_...`).

## 4. Changelog
| Date | Scope / Files Changed | Verified Result / Artifact | Git Status |
|---|---|---|---|
| 2026-12-27 | Init `kti_mtic2027/` (`.gitignore`, `RESEARCH_RULES.md`, `notes/PROGRESS.md`, `notes/DECISIONS.md`, `bahan/Riset Data dan Mitra QUICK-EIT.md`) | Struktur terpadu di repo tim, aturan hemat token & pathway auto-push aktif | Pushed (`366e49f`) |
| 2026-12-27 | Tambah `01_slr_protocol_and_screening.md`, `02_literature_bank_apa7.md`, `03_technical_sync_eit_project.md`, `MASTER_KNOWLEDGE_BASE.md`; update `PROGRESS.md` & `DECISIONS.md` | PRISMA 2020 real (`344→18`), **34/34 DOI terverifikasi (`0 unresolved`)**, 50 referensi APA 7th, 0 sumber informal, 100% sinkron `EIT-Project` | Pushed (`4592612`) |
| 2026-12-27 | Unduh 18/31 PDF Open Access ke `papers_raw/` + ekstraksi `papers_md/` (gitignored) & buat `04_paper_download_checklist.md` | 18 PDF OA siap verifikasi *full-text*, 13 paper berbayar/terproteksi tercatat judul & DOI untuk unduh manual via akses kampus | Pushed (`b57a483`) |
| 2026-12-27 | Ekstraksi 11 PDF manual + 2 txt/bib ke `papers_md/` (`31/31` lengkap) & koreksi tahun `Ariwanto et al. (2025)` dari header PDF | **29/31 *full-text* PDF + 2/31 abstrak/bib** siap verifikasi *grep* saat penulisan; `02`, `04`, & `MASTER_KNOWLEDGE_BASE.md` disinkronkan | Pushed (`02bac3f`) |
| 2026-12-27 | Tambah `05_outline_master_kti.md` (Outline Master Bab I–V + Lampiran sesuai template MTIC 2027) & update `PROGRESS.md` | Struktur final, PIC, tabel/gambar, dan pemetaan angka/sitasi terkunci | Pushed (`80149ff`) |
| 2026-12-27 | Tulis draf `drafts/bab1_pendahuluan.md` (Subbab 1.1–1.5 + Tabel 1.1) & update `PROGRESS.md` | EYD V baku, sitasi APA 7th terverifikasi, 100% sinkron `MASTER_KNOWLEDGE_BASE.md`, 0 angka rekaan | Pushed (`7066361`) |
| 2026-12-27 | Revisi `drafts/bab1_pendahuluan.md` (narasi lebih mengalir, Rumusan Masalah bentuk pernyataan, Tujuan fokus dampak non-teknis) | Bab I jauh lebih tajam & ramah juri lintas disiplin; 100% angka & sitasi tetap terverifikasi | Pushed (`82af0ec`) |
| 2026-12-27 | Tulis draf `drafts/bab2_kajian_pustaka.md` (Subbab 2.1–2.4 + Tabel 2.1 Matriks SOTA 18 studi PRISMA 2020) & update `PROGRESS.md` | EYD V baku, 25 sitasi APA 7th terverifikasi, 100% sinkron `MASTER_KNOWLEDGE_BASE.md` & `03_technical_sync_eit_project.md` | Pushed (`99c194c`) |
| 2026-12-27 | Buat 4 grafik 300 DPI serif (`figures/fig1_1`–`fig2_2`) + 7 tabel CSV (`figures/data/`) via `scripts/generate_figures_bab1_bab2.py`; padatkan narasi Bab I & II | Teks Bab I & II dipangkas jauh lebih ringkas dan visual; seluruh grafik teraudit visual nol tumpang tindih & 100% terverifikasi | Pushed (`f615ed0`) |
| 2026-12-27 | Tulis draf `drafts/bab3_metode_penelitian.md` (Subbab 3.1–3.5, Gambar 3.1–3.2 Mermaid, Tabel 3.1–3.2) & update `PROGRESS.md` | Padat & terstruktur, 100% sinkron protokol PRISMA 2020 (`01`) & teknis `EIT-Project` (`03`) | Pushed (`5354754`) |
| 2026-12-27 | Export `drafts/QUICK-EIT_Bab1_Bab2_MTIC2027.docx` via `scripts/build_docx_bab1_bab2.py` (A4, margin 3 cm, Times New Roman 12/14 pt, spasi 1,5, 2 tabel, 4 grafik 300 DPI) | 100% font Times New Roman, 0 sisa sintaks markdown (`*`/`$`/`` ` ``), siap buka/unggah ke Word atau Google Docs | Pending push |
