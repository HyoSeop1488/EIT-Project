# Step 3B-1 Report — Dielectric Promotion & Modular `src/` Helpers

- **Date:** `2026-12-26`
- **Branch:** `feat/step3b-1` (branched cleanly from `main` at `db1b743`, `UNCOMMITTED_PENDING_REVIEW`)
- **Python Environment:** `./.venv_eit/bin/python` (`Python 3.11.15`; zero new dependencies added)
- **Verification Artifacts:** [`verify_step3b1.py`](scripts/verify_step3b1.py) | [`verify_step3b1.txt`](logs/verify_step3b1.txt) | [`verify_step3b1.json`](results/verify_step3b1.json) | [`smoke_summary.json`](results/smoke_parity/smoke_summary.json)

---

## 1. Files Created & Modified (Exact Line Counts)

| File | Action | Lines | Role |
|---|---|---:|---|
| [`configs/dielectric_params.json`](../../configs/dielectric_params.json) | Modified | `925` | Schema `1.1`: preserves Stage 2A single-range/assumptions verbatim; promotes 12 dual-freq (`10/100 kHz`) slots, Yang 2017 `z_l(ω)` anchor, and 11 raw Cole–Cole sensitivity entries |
| [`src/__init__.py`](../../src/__init__.py) | Modified | `8` | Version bump `0.1.0` → `0.2.0` and module listing docstring |
| [`src/protocols.py`](../../src/protocols.py) | Created | `314` | `adj_d1` (`208`), `skip1_d2`–`skip5_d6` (`192`), `opp_unique_d8` (`96`), `hybrid_budget` (`200`), `hybrid_full` (`400`), `rel-order`, `flip+180°`, and exact axis-flip maps |
| [`src/cem_2d.py`](../../src/cem_2d.py) | Created | `966` | Real `float64` & non-Hermitian symmetric `complex128` 2D saddle-point CEM solvers (`h_z = 1.0 m` slice), 4-layer elliptical & jittered head meshes, air-safe `tag_offset` / `shift_tags_for_air`, 4th-order FD check (`eps_rel=1e-3`) |
| [`src/features.py`](../../src/features.py) | Modified | `269` | Extended non-destructively (`+123` lines): `extract_f_abs`, `normalize_global_l2`, `rescale_alpha_real`, `align_alpha_complex`, `calibrate_ci_complex`; Stage 3A `EXTRACTORS` dict untouched |
| [`src/tinygn.py`](../../src/tinygn.py) | Created | `691` | Unclipped Tikhonov/NOSER `GN_Tikhonov_abs`, `gcv_and_lcurve`, polar-grid projection, low-rank SVD compression, simulated symmetric `int8` inference, pure-NumPy `TinyCircular1DCNN` & gradient check |
| [`eit_audit/stage3b_1/scripts/verify_step3b1.py`](scripts/verify_step3b1.py) | Created | `833` | 7-group verification suite (zero writes to frozen archives) |

No edits were made to `src/sim_pyeit.py`, `src/models.py`, `src/real_val.py`, `src/train_eval.py`, `configs/baseline_mvp.json`, `README.md`, `AGENTS.md`, `notebooks/colab_runner.ipynb`, `.gitignore`, `requirements-colab.txt`, or any frozen `eit_audit/stage1a..3b_explore_*/` directory.

---

## 2. `configs/dielectric_params.json` Promotion Table (`10 / 100 kHz`)

Source: [`proposed_dielectric_params_verified.json`](../stage3b_explore_fdeit/results/proposed_dielectric_params_verified.json) (`schema_version: "1.1-proposal"`).

- **Preserved verbatim vs `HEAD:configs/dielectric_params.json`:** `verified_pdf_single_range_10_100kHz` (`True`) and `assumptions_currently_used_in_stage2a` (`True`).
- **Programmatic status counts (`12` core slots):**
  - `VERIFIED_PRIMARY_LITERATURE`: **`8`**
  - `VERIFIED_PRIMARY_LITERATURE_PROXY_COMPOSITE_TISSUE`: **`1`** (`scalp`, Gabriel 1996c `muscle` proxy verbatim)
  - `VERIFIED_PRIMARY_LITERATURE_FRESH_AND_CLOTTED_BRACKET`: **`1`** (`hemorrhage`, fresh Gabriel blood + clotted Yang 2016/2017 `σ = 0.07942 S/m`; `eps_r = 5000.0` explicitly tagged `PARAMETRIC_PLACEHOLDER`)
  - `PARAMETRIC_PATHOLOGY_BRACKET`: **`2`** (`vasogenic_edema`, `glioblastoma`; both `doi_or_db = "NEEDS_MANUAL_CITATION_CHECK"`)
- **Additional promoted anchors:** `contact_impedance_anchor_yang2017` (`10 kHz`: `420 - 430j Ω` / `[0.042, -0.043] Ω·m²`; `100 kHz`: `96 - 26j Ω` / `[0.0096, -0.0026] Ω·m²`, `10.1371/journal.pone.0170563`) and `sensitivity_extras_cole_cole` (`11` raw 4-pole Cole–Cole entries including `bone_cancellous`, `skin_wet`, `skin_dry`, `fat_not_infiltrated` + evaluated `10/50/100 kHz` table).

| Tissue Key | `σ(10k)` [S/m] | `ε_r(10k)` | `σ(100k)` [S/m] | `ε_r(100k)` | `verification_status` | `doi_or_db` |
|---|---:|---:|---:|---:|---|---|
| `scalp` | `0.340831` | `25908.71` | `0.361849` | `8089.15` | `VERIFIED_PRIMARY_LITERATURE_PROXY_COMPOSITE_TISSUE` | `10.1088/0031-9155/41/11/003` |
| `compact_skull` | `0.02043` | `521.63` | `0.020791` | `227.64` | `VERIFIED_PRIMARY_LITERATURE` | `10.1088/0031-9155/41/11/003` |
| `csf` | `2.0` | `109.0` | `2.0` | `109.0` | `VERIFIED_PRIMARY_LITERATURE` | IFAC Appendix C (`row 593`) |
| `white_matter` | `0.069483` | `12467.95` | `0.081846` | `2107.63` | `VERIFIED_PRIMARY_LITERATURE` | `10.1088/0031-9155/41/11/003` |
| `gray_matter` | `0.11487` | `22241.13` | `0.133668` | `3221.84` | `VERIFIED_PRIMARY_LITERATURE` | `10.1088/0031-9155/41/11/003` |
| `vasogenic_edema` | `0.118` | `12467.95` | `0.123` | `2107.63` | `PARAMETRIC_PATHOLOGY_BRACKET` | `NEEDS_MANUAL_CITATION_CHECK` |
| `glioblastoma` | `0.3` | `33361.69` | `0.375` | `4832.77` | `PARAMETRIC_PATHOLOGY_BRACKET` | `NEEDS_MANUAL_CITATION_CHECK` |
| `hemorrhage` (fresh) | `0.700038` | `5248.17` | `0.702922` | `5120.01` | `VERIFIED_PRIMARY_LITERATURE_FRESH_AND_CLOTTED_BRACKET` | `10.1088/0031-9155/41/11/003; 10.3390/s17040791` |
| `hemorrhage.clotted_blood_yang2016` | `0.07942` | `5000.0`* | `0.07942` | `5000.0`* | `eps_r_status`: `PARAMETRIC_PLACEHOLDER` | Yang 2017 Table 1 / Yang 2016 Fig 4a |
| `muscle` | `0.340831` | `25908.71` | `0.361849` | `8089.15` | `VERIFIED_PRIMARY_LITERATURE` | `10.1088/0031-9155/41/11/003` |
| `fat` | `0.042954` | `911.57` | `0.043402` | `101.49` | `VERIFIED_PRIMARY_LITERATURE` | `10.1088/0031-9155/41/11/003` |
| `cortical_bone` | `0.02043` | `521.63` | `0.020791` | `227.64` | `VERIFIED_PRIMARY_LITERATURE` | `10.1088/0031-9155/41/11/003` |
| `blood` | `0.700038` | `5248.17` | `0.702922` | `5120.01` | `VERIFIED_PRIMARY_LITERATURE` | `10.1088/0031-9155/41/11/003` |

\*`hemorrhage.clotted_blood_yang2016` `eps_r_f1 = eps_r_f2 = 5000.0` is `PARAMETRIC_PLACEHOLDER` (conductivity `0.07942 S/m` is cited from primary literature). `scalp` uses Gabriel (1996c) `muscle` as a composite-tissue proxy.

---

## 3. Verification Suite Summary (`verify_step3b1.py` — `8.14 s` total)

| Group | Status | Verified Key Residuals / Checks | Elapsed (`s`) |
|---|---|---|---:|
| `1. stage3a_parity` | **PASS** | `src.train_eval --smoke` vs `stage2b_reconciliation.csv`: `max \|diff\| = 3.75e-06` (`<= 1e-5`); `extremity bin 40dB=0.91696`, `s8=0.75000`, `cranial bin 40dB=0.76919`, `s8=0.56000`; `sim_pyeit` complex guard `True`; `4` notebook cells parsed | `4.221` |
| `2. dielectric_schema` | **PASS** | Single-range & Stage 2A assumptions identical to `HEAD`; all `12` core slots & `11` raw Cole–Cole tables match proposal verbatim; `GBM`/`edema` `NEEDS_MANUAL_CITATION_CHECK`, clotted `ε_r` `PARAMETRIC_PLACEHOLDER` | `0.017` |
| `3. protocols` | **PASS** | Counts `adj_d1=208`, `skip1_d2..skip5_d6=192`, `opp_unique_d8=96` (`0` antiparallel dups), `hybrid_budget=200`, `hybrid_full=400`; `rel-order` round-trip `0.0`, `45°` `np.roll` `4.66e-15`; `flip+180°` involution `0.0`, physical `2.89e-15`; exact node-reflected CEM axis-flip `mx`/`my` `8.99e-15–1.35e-14` (`inv=0.0`) | `0.674` |
| `4. cem_2d` | **PASS** | Real: `sym=0.0`, `gauge=3.55e-15`, `mu=1.23e-15`, `cons=1.56e-15`, `bip=2.22e-15`, `rec=4.47e-15`, `J_fd4=6.89e-08`. Complex128: `sym=0.0`, `real_par=1.14e-15`, `imag_leak=0.0`, `gauge=3.55e-15`, `bip=3.68e-16`, `rec=6.67e-15`, `J_fd4=2.40e-08`. Zero-jitter `(6.66e-15, 1.21e-14)`, `tag_offset=1` err `0.0`, `skip5_d6` `e0` mask `144/192` | `1.296` |
| `5. calibration` | **PASS** | `+3.0%` jump: `alpha=1.030000000000000`, `res=2.26e-14%`; `alpha_c`: `155.7000°`, `res=1.21e-14%`; Nolte-profile `c_i` (`skip5_d6`): raw `163.46%` → normal `9.73e-15%` (`t20=0.0463%`); `hybrid_full`: raw `167.79%` → normal `1.09e-14%` (`t20=0.0380%`) | `0.085` |
| `6. tinygn_circcnn` | **PASS** | Grad check `2.63e-06` (`< 1e-5`); `eq45` `cw=0.0`, `ccw=0.0`; bin shift inv `0.0`; unclipped `lam_rel=50/200` finite; `skip5_d6` `grid96_svd_k12` (`4,324 B`) + `CircCNN_tiny(C=12)` (`1,464 B`) = **`5,788 B`** (`17,580` MACs); `hybrid_full` `grid48_svd_k8` (`4,036 B`) + `CircCNN_tiny(C=25)` (`1,932 B`) = **`5,968 B`** (`25,196` MACs) (`<= 24,576 B`) | `1.766` |
| `7. hygiene` | **PASS** | `12` files scanned (`src/*.py`, `configs/*.json`, `smoke_summary.json`): `0` hits for absolute local paths, local file URI schemes, private report directories, emails, phones, or secrets; `0` frozen-archive edits; `0` protected-file edits | `0.077` |

**Overall:** `ALL_PASS` (`8.137 s`).

### Verification Note on Test Fixture Adjustment

Initial run of check `[3/7]` flagged `mx_err ≈ 5.5e-4` when placing two separate circular inclusions `(0.030, ±0.018)` on the coarse `CEMMesh`, caused by asymmetric discrete triangle hits (`42` vs `40` triangles) from the `−2.8125°` boundary start offset. Switching the algebraic test to an exact node-reflected mesh (`x → -x` / `y → -y` with `_compute_tri_geometry`) confirmed machine-precision parity (`8.99e-15–1.35e-14`, involution `0.0`). In addition, `--out-dir` in the subprocess call was switched to a relative path (`./eit_audit/stage3b_1/results/smoke_parity`) so `verify_step3b1.txt` stays free of absolute local paths.

---

## 4. Scope Boundaries & Deferred Items

- **Physical & MCU boundaries (unchanged):**
  - `src/cem_2d.py` models a **2D unit-depth slice (`h_z = 1.0 m`)** only; **3D complex `fdEIT` is `NOT_YET_TESTED`**.
  - `src/tinygn.py` reports **`ESTIMATED_INT8_BYTES`**, **`SIMULATED_INT8_EVAL`**, and **`DESKTOP_CPU_TIMING_ONLY`** — physical MCU Flash/SRAM/latency on `ESP32-S3` or `STM32 Cortex-M4` is `NOT_YET_TESTED`.
- **Protocol decision preserved open:** Both `skip5_d6` (`M=192`) and `hybrid_full` (`M=400`) are exposed cleanly alongside Stage 3A default `adj_d1` (`M=208`); no single Phase 3C protocol is locked yet.
- **Intentionally deferred:**
  - `#4B` AFE/MUX hardware reference audit (`UNVERIFIED`).
  - Optional non-Hermitian complex 3D `fdEIT` run on WWU DUNEuro `3888381`.
  - Manual human primary-literature verification of `glioblastoma` and `vasogenic_edema` dual-frequency dispersion (`NEEDS_MANUAL_CITATION_CHECK`).
  - `README.md` / `notebooks/colab_runner.ipynb` refresh and root `LICENSE` selection (`TBD`).
  - Notice `verify_phase3a.py` inside frozen `eit_audit/stage3a/` asserts old `null` dielectric slots and writes into `stage3a/`; parity was verified non-destructively inside `eit_audit/stage3b_1/` instead.
