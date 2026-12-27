# DECISIONS.md — Catatan Keputusan Penting QUICK-EIT KTI

| Tanggal | Keputusan | Alasan |
|---|---|---|
| 2026-12-27 | Menyatukan folder KTI sebagai `kti_mtic2027/` di dalam repo tim `HyoSeop1488/EIT-Project` dengan `.gitignore` lokal | Memudahkan sinkronisasi satu repo dengan rekan tim, sambil tetap mematuhi `AGENTS.md` §7 (PDF/DOCX pihak ketiga, `papers_raw/`, `papers_md/`, dan path lokal absolut di-ignore agar aman untuk repo publik). |
| 2026-12-27 | Menyiapkan bahan literatur & protokol SLR PRISMA 2020 terlebih dahulu sebelum menyusun Outline & draf Bab I–V | Memastikan Novelty dan Bab I–II lahir dari bukti terverifikasi, tanpa bentrok dengan Bab III (SLR ditempatkan sebagai Tahap 1 ringkas di Bab III dan hasilnya sebagai Matriks Novelty di Bab II). |
| 2026-12-27 | Mengimpor skill `literature-review` dan menerapkan aturan hemat token + pathway auto-push `PROGRESS.md` | Menjaga konsistensi verifikasi DOI/APA 7th, efisiensi konteks, dan jejak pembaruan otomatis ke GitHub tim. |
| 2026-12-27 | Mengunci Mode SLR **Opsi A (PRISMA 2020 Terukur)** dengan pencarian API publik (PubMed + OpenAlex + arXiv + Scopus AI suplementer) | Menghasilkan hitungan identifikasi–duplikasi–skrining–inklusi (`344 → 302 → 66 → 18`) yang 100% jujur, *reproducible*, dan bebas fabrikasi, serta mengonfirmasi 34/34 DOI terdaftar via `verify_citations.py`. |
| 2026-12-27 | Mengeluarkan sumber informal (Quora, Scribd, blog) dari Bank Literatur & Daftar Pustaka Induk | Menjaga kredibilitas ilmiah KTI MTIC 2027 dengan hanya mensitasi jurnal *peer-reviewed* terverifikasi dan laporan resmi (WHO, IARC, OECD, Kemenkes, BPJS, PERKI, IEC, UN). |
