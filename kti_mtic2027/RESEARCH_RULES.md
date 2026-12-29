# RESEARCH_RULES.md — Aturan Kerja, Hemat Token & Auto-Push (QUICK-EIT KTI MTIC 2027)

Berlaku untuk semua AI agent (AGY, Claude Code, dll.) yang bekerja di `kti_mtic2027/` dalam repositori `HyoSeop1488/EIT-Project`.
Baca file ini bersama [`../AGENTS.md`](../AGENTS.md) dan [`../eit_audit/progress.md`](../eit_audit/progress.md) sebelum menyusun atau mengutip data teknis.

## 1. Konteks Proyek & Batas Repo Publik
- **Target:** KTI MTIC 2027 (Subtema 01: Perangkat Medis & Instrumentasi Biomedis; deadline Tahap 1: 9 Jan 2027).
- **Sinkronisasi Repositori:** Seluruh angka simulasi, dataset, model TinyML, dan keterbatasan fisika wajib 100% sinkron dengan `../README.md`, `../eit_audit/progress.md`, `../configs/`, dan laporan/CSV di `../eit_audit/`.
- **Repo Publik (`HyoSeop1488/EIT-Project`):** JANGAN pernah commit secret/token, data pribadi (email/HP/alamat), path lokal absolut, PDF pihak ketiga (`papers_raw/`, `bahan/*.pdf`, `bahan/*.docx`), atau dump teks penuh paper (`papers_md/`). Semua itu sudah di-ignore di `kti_mtic2027/.gitignore`.
- **Batas Folder Rekan Tim:** Jangan ubah `../src/`, `../configs/`, `../notebooks/`, atau arsip `../eit_audit/stage*/` tanpa konfirmasi eksplisit.

## 2. Sumber Kebenaran (Single Source of Truth)
- `bahan/`       : Dokumen acuan asli (template, mekanisme MTIC, Scopus AI, riset data & mitra). **Read-only** (PDF/DOCX gitignored; markdown ringan boleh dilacak).
- `papers_raw/`  : PDF artikel ilmiah asli untuk SLR/sitasi. **Read-only & gitignored.**
- `papers_md/`   : Teks hasil ekstraksi PDF untuk pencarian hemat token. **Gitignored.**
- `notes/`       : Protokol SLR PRISMA 2020, bank literatur, matriks novelty, log skrining, `PROGRESS.md`, dan `DECISIONS.md`.
- `drafts/`      : Draf naskah per bab (Abstrak, Bab I–V, Daftar Pustaka, Lampiran).
- `scripts/`     : Skrip utilitas lokal (parsing sitasi, cek DOI via `verify_citations.py`).

## 3. Aturan Bukti & Anti-Halusinasi (Wajib)
- Setiap angka/klaim dari literatur WAJIB disertai sumber akurat (Penulis, Tahun, hlm/Tabel/Gambar) dan DOI/tautan resmi yang terverifikasi (cek pakai skill `literature-review` → `scripts/verify_citations.py`).
- Hindari sumber informal (Quora, Scribd, blog) di Daftar Pustaka KTI; gunakan sumber primer/resmi (jurnal terindeks, WHO, OECD, Kemenkes, BPJS, buku pedoman).
- Setiap angka eksperimen QUICK-EIT WAJIB merujuk langsung ke CSV/JSON/laporan di `../eit_audit/`.
- Jika suatu detail tidak dilaporkan di paper/repo, tulis `N/R` atau `UNVERIFIED` / `NEEDS_MANUAL_CITATION_CHECK` — **dilarang menebak**.
- Tandai secara eksplisit: **TERBUKTI** (ada file/hasil hitung) vs **DUGAAN** / **SIMULASI** (`ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`, 2D vs 3D).
- Dilarang membandingkan angka antar-paper dengan protokol/dataset berbeda tanpa label *"tidak setara"* dan penjelasan bedanya.
- Semua hitungan (persentase, rasio, margin dB) dikerjakan dengan kode/skrip, bukan dihitung di kepala.

## 4. Aturan Hemat Token (Wajib)
- **Tulis ke file, ringkas di layar:** Jangan cetak output panjang, tabel mentah, atau log panjang ke layar; simpan ke `notes/` atau `drafts/`, lalu tampilkan ringkasan padat saja.
- **Jangan baca file besar utuh:** Untuk PDF/CSV/markdown besar, gunakan `offset`/`limit`, `grep`, atau ekstrak ke `papers_md/` dulu lalu `grep`.
- **Gambar lewat contact sheet:** Jangan buka banyak gambar satu per satu; gabungkan dulu jadi *contact sheet* bila perlu inspeksi visual.
- **Delegasikan pekerjaan panjang ke subagent:** Gunakan subagent (`research` / `self`) untuk audit massal, penyaringan banyak paper, atau verifikasi sitasi dalam jumlah besar agar konteks utama tetap ramping.
- **Skrip sementara di `/tmp/`:** Jangan penuhi folder kerja dengan skrip sekali pakai.

## 5. Pathway Update Pengetahuan, Laporan Progres & Auto-Push GitHub (Wajib)
Setiap ada perubahan berarti (pengetahuan baru, hasil skrining SLR, verifikasi sitasi/DOI, keputusan desain naskah, atau draf subbab selesai), WAJIB jalankan pathway berikut secara berurutan:
1. **Sinkronkan dulu:** Jalankan `git pull --rebase origin main` sebelum commit agar tidak bentrok dengan commit rekan tim.
2. **Catat di `notes/PROGRESS.md`:** Perbarui *Current Snapshot*, pindahkan pekerjaan selesai ke *Completed Milestones* (path relatif & angka terverifikasi), perbarui *Open Gaps*, dan tambahkan 1 baris bertanggal ke tabel *Changelog*.
3. **Catat keputusan penting di `notes/DECISIONS.md`:** Tanggal, keputusan final, dan alasannya.
4. **Audit keamanan & allowlist (Wajib):**
   - Dilarang `git add .` atau `git add -A`. Stage hanya file spesifik di dalam `kti_mtic2027/`.
   - Cek `git diff --cached --name-only` dan pastikan nol secret/token, nol data pribadi, nol path lokal absolut (`/home/...`), dan nol PDF/biner pihak ketiga.
5. **Auto-commit & push ke `origin main` (`HyoSeop1488/EIT-Project`):**
   - Format pesan commit: `docs(kti): <ringkasan perubahan berarti>` atau `notes(slr): <ringkasan>`.
   - Jangan pernah force-push.

## 6. Gaya Bahasa & Skill Aktif
- **Bahasa Naskah:** Bahasa Indonesia akademis baku sesuai **EYD V** (istilah asing dicetak miring), sitasi **APA Style 7th Edition**, target Turnitin ≤ 20%.
- **Skill Riset Aktif:** `literature-review` (workflow 7 fase, PRISMA 2020, `verify_citations.py`, `search_databases.py`).
