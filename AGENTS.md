# AGENTS.md — Operational Rules & Handoff Guide for EIT-Project

Concise single source of operational rules, verified landmines, and safety guardrails for future `agy` CLI and Gemini sessions working on `HyoSeop1488/EIT-Project`. Keep this file lean (rules, invariants, and pointers only); store history, metrics, hashes, open decisions, and roadmaps in [`eit_audit/progress.md`](eit_audit/progress.md).

## 1. Session Startup Protocol (Mandatory)

Before editing files or quoting project results in a new session:

1. Read `AGENTS.md` (this file).
2. Read [`eit_audit/progress.md`](eit_audit/progress.md).
3. Read [`README.md`](README.md).
4. Run `git status --short` and `git log -n 5 --oneline`.
5. Open the backing source/CSV/JSON files directly before citing any metric, formula, flag, or status.

*Handoff note:* In web chat sessions (e.g., Gemini), attach `AGENTS.md` and `eit_audit/progress.md` at session start. In CLI sessions that do not auto-load `AGENTS.md`, explicitly instruct the agent to read both files first.

## 2. Core Non-Negotiable Rules (Anti-Hallucination & Verification)

- **No assumptions allowed (*dilarang berasumsi*):** Every technical claim, metric, ratio, dB margin, CLI flag, citation, DOI, license, or hardware spec must come directly from inspected script/CSV/JSON/log outputs or verified primary literature on disk.
- **Verify arithmetic independently:** Recompute ratios and `-20 * log10(rel_shift)` margins from raw CSV/JSON floats whenever reporting them, tagging `0 dB` vs `+10 dB` explicitly.
- **Label gaps explicitly:** Use `UNVERIFIED`, `NEEDS_MANUAL_CITATION_CHECK`, `UNKNOWN`, `NOT_YET_TESTED`, or `NOT_PRESENT_LOCALLY`. Never fill missing evidence from memory.
- **Respect simulation boundaries:** Never present `ESTIMATED_INT8_BYTES`, `SIMULATED_INT8_EVAL`, `DESKTOP_CPU_TIMING_ONLY`, 2D unit-depth (`h_z = 1 m`) slices, or `PARAMETRIC_*` sweeps as physical MCU, 3D, or clinical results.

## 3. Mandatory `eit_audit/progress.md` Maintenance

After completing any code, config, experiment, audit, report, docs, or commit change — before ending the task/session — update [`eit_audit/progress.md`](eit_audit/progress.md):

1. Refresh **Current Snapshot** (date, branch, `HEAD` commit, core code status, truthful `git status` state).
2. Move completed work into **Past Progress** with relative backing-file links and verified numbers.
3. Update **Open Caveats**, **Future Plans**, or **Open Team Decisions** if scope or findings changed.
4. Append a dated row to the **Changelog** table (`Date | Scope / Files Changed | Verified Result / Artifact | Commit / Status`).
5. Update **Future Plans / Roadmap** (§4) with concrete, evidence-driven next steps whenever new findings shift project direction — do not leave stale plans behind.
6. During read-only exploration runs, leave `eit_audit/progress.md` untouched until the checkpoint commit, then update it in the same commit (refreshing the previous commit's pushed hash).

## 4. Tooling, Download & Security Hygiene

- **Check CLI help first:** Never guess flags/subcommands for `kaggle`, `zenodo`, or other CLIs; run `--help` or inspect API constraints before querying.
  - **Verified pagination traps:** `kaggle datasets list` (CLI `2.2.6`) silently ignores `--page-size 200` and truncates at `20` rows/page (`CAPPED_AT_20`) — use `kaggle search -t dataset --page-size 200` or paginate `-p 1..N`. Unauthenticated Zenodo REST API (`/api/records`) enforces `size <= 25`.
- **Downloads & untrusted files:**
  - Always distinguish SI (`MB`/`GB`) vs binary (`MiB`/`GiB`) units.
  - Verify checksums (`MD5`) after large downloads and inspect partial markers (`*.kaggle-partial`) before deleting or re-downloading.
  - Never pipe remote installers (`curl | sh`, `wget | sh`).
  - Never execute downloaded third-party dataset scripts (e.g., `ERTForward.py`, `LoadData.m`, `Codes_Python.zip`) — static text inspection only.
  - Always inspect `.pkl` files with `pickletools.genops` (opcode stream, zero execution) and deserialize strictly via an allowlisted `RestrictedUnpickler`.
- **Secrets:** Never read, print, or log credentials/tokens (`~/.kaggle/credentials.json`, `.env`, API keys). Existence checks (`YES`/`NO`) only.

## 5. Known Project Landmines (Do Not Rediscover)

- **`pyeit==1.2.4` & NumPy 2.x:**
  - `pyeit.mesh.layer_circle()` crashes under NumPy 2.x (`np.int` removed in `pyeit/mesh/mesh_circle.py:62`); use `CompatibleMeshCircle` in [`src/sim_pyeit.py`](src/sim_pyeit.py) — never edit `site-packages`.
  - On Google Colab, install with `pip install --no-deps pyeit==1.2.4` so Colab's native CUDA `torch` is not downgraded.
  - `pyeit 1.2.4` is **PEM-only** (no contact impedance `z_l`). Float `el_pos` fails with `IndexError`; continuous jitter must rotate `mesh.node[el_pos]` on a copy.
  - **Silent complex truncation:** Passing complex `perm` to a real-initialized `PyEITMesh` silently drops `.imag`; always initialize `perm_init=1.0+0j` (`complex128`).
- **Simulation, solver & split hygiene:**
  - Keep mesh-independent splits (`n_layer=8` train/val vs `n_layer=10` test_mesh/test_multi) and guard inclusion sampling with `n_el_inc >= 1`.
  - `pyeit` `parser_meas="std"` sorts pairs globally per row; reorder by excitation-relative `(m - ex_a) % 16` (`rel-order`) so rotations are exact `np.roll`. `n_fan=8` meshes have 8-fold exact symmetry, and `skip3_d4` `flip+180°` requires exact permutation maps (not naive column reversal).
  - `protocol.create(n_el=16, dist_exc=8)` returns 16 antiparallel duplicate pairs (`max|v[:96] + v[96:]| = 0`); use `opp_unique` (`ex_mat[:8]`, `M=96`).
  - Use `V_ref_subj` (subject-referenced baseline) and `global_l2` normalization rather than `channelwise_abs` (which amplifies white noise on small opposite-side channels).
  - On multi-layer CEM heads, never cap Tikhonov `λ_rel` at `0.5` (interior optima shift to `10–500`), and use 4th-order FD at `eps_rel=1e-3` behind skull+CSF (`1e-6` suffers float64 cancellation). Loose-electrode masking still leaves `0.08–0.14%` passive-shunt residual.
  - Simultaneous dual-frequency excitation is mandatory: asynchronous `±0.50°` jitter worsens `fdEIT` artifact (`2.924%` `skip5_d6`, `2.980%` `hybrid_full`), and `1-el 5×` dry contact at `100 kHz` hurts `4.3×` more than at `10 kHz`.
  - On real tank/time-series data, use grouped/block CV — never leaky random frame splits.
  - **Promoted `src/` module landmines:**
    - `src.protocols.build_protocol_pairs` defaults to `rel_order=True` and emits `(k+1, k)` polarity — pass `rel_order=False` for flat `std` channel order (e.g., `KIT4`/`Nolte`).
    - Masked `NOSER` (`p > 0`) drops `s_col` beneath masked electrodes (`63× → 116×` blow-up on `KIT4`) — use `p=0.0` or `s_col_ref`/`s_col_floor_frac` in [`src/tinygn.py`](src/tinygn.py), and keep `TinyGN k=12` in the damped `λ_rel >= 10` regime.
    - `rank1_detrend` with `cal_frames=None` on lesion-rich batches removes the lesion dipole — pass `u_axis` or disjoint null `cal_frames` (`K >= 8`; `allow_blind_batch_svd=False` in [`src/robust_pperp.py`](src/robust_pperp.py)).
    - `SharedEquivCircCNN` (`normalize_l2=False`, even with `1:1` balanced BCE `pos_wb` at `src/circ_cnn_shared.py:838`) hits an inverted low-norm bias under `H0_r32 @ 78 dB` (`ID Spec=0.1875/0.0850`, `wnFPR=0.970–1.000`) and retains latent `Ens_M_r32` bias (`prob_zero=0.780/0.654`, `wnFPR=0.640–0.850`); keep `H0_r32` diagnostic-only and pair `Ens_M_r32` + `shape_max95_Mval` with `audit_zero_and_white_noise_fpr(...)` (do not flip `normalize_l2` or force `StandardScaler` by default).
- **Verified dataset traps:**
  - `eehernandez/eit-signal-reconstruction` (`1022.1`): Block 0 (`# Counter:2`) corrupted (up to `30,053`), `0.311%` clipping at `4095`, trailing footer `['Unknown Circles:', '0']`, NO empty-tank ref, `128 Hz` metadata sampling rate conditional / carrier freq `UNVERIFIED`.
  - `tarktunataalt/breast-tissue-impedance-measurements`: duplicate row `60` (`105` unique of `106`); derived summary features, not raw sweeps.
  - `paulopinheiro/fem-simulation`: `unknown` license, `11,264` rows (not `11,520`), `150–201×` contrast (`B1–B7` `150–200×`, `B8` `151–201×`), `B8` full-mesh noise, `270` identical noiseless Normal rows — static `ERTForward.py` template only.
  - Zenodo `24120439` (KIT4/KIT5): excitation frequency `UNKNOWN` in all docs/files.
  - Zenodo `14833292` (Nolte): `pla_target.pkl` is real `float64` (`|V|`, `64×64`, `13,718` rows with dup at `7482`) — never compare to complex noise; `voltage_diff` = `(V_1kHz − V_500kHz)/V_500kHz` (`rel_err = 730.01×` vs `V500−V1`, max `356.0`) — exclude downstream; `potato_target.pkl` (`64×64`, `13,717` rows) has phase rotation (`circ_med=+162.67°`; Stage 1C-C `+155.7°`), `0.55–2.84×` gain (`p10–p90`), and `Run 5→6` jump (`V500` `15.14%` vec / `V1 +3.04%` norm); handedness reversed vs `pyeit` (`flip_b=True, flip_i=True, shift=0, +180°`).
  - Zenodo `25520786`: European comma decimals and 215-line config header (no column names).
  - Zenodo `3888381` (`realistic_tet_mesh_6c.msh`): mesh `tag=0` (scalp) collides with air `0` unless shifted (`tag + 1`); `+Y/-Y` L/R chirality `UNVERIFIED` without MRI header.

## 6. Reproducibility & Metric-Reporting Discipline

- Run local Python strictly via `./.venv_eit/bin/python` (`Python 3.11.15`, never mutate system Python).
- Log `SEED`, wall time, package versions, and exact CSV/JSON backing paths in every experiment report.
- Always state unambiguously: metric name, **median vs mean** (e.g., `PE/R`), **fixed vs val-tuned threshold** (e.g., `th=0.50` vs `th=0.30`), **`0 dB` vs `+10 dB` SNR margin**, **rounded vs unrounded inputs**, and **physical scope** (`2D h_z=1 m` vs `3D FVM 4.0 mm` vs real tank).

### Too-Good-To-Be-True Gate (Leakage vs Overfitting Audit)

Treat any surprisingly high metric or jump as suspect until audited. Separate **data leakage** (invalid/inflated evaluation where test information enters training, preprocessing, or selection) from **overfitting** (memorized training patterns that fail to generalize):

- **Disjoint splits:** Split `train`/`val`/`test` across physical objects/subjects, lesions, sessions, meshes, and spatial/temporal blocks — zero template copies or duplicate rows across splits.
- **Fit strictly on `train`/`val`:** Fit scalers, `P⊥` nuisance bases, `c_i` calibration, `λ`/`C`/`α`, early stopping, and `Spec >= 0.95` thresholds without peeking at `test`.
- **Full diagnostics:** Report `train`/`val`/`test_ID`/`test_OOD` side-by-side with learning curves, unique `N` (separate from MC noise draws), chance baselines, and sampling-bound parity (`r_min`, contrast, noise).
- **Threshold & confound checks:** Verify actual `test_OOD` specificity at the `val`-locked threshold, label single-draw vs MC averages explicitly, and audit preprocessing variance-scaling confounds (e.g., fixed-variance `CM-rem`).
- **Honest gate:** Do not promote or cite headline jumps until this audit passes; log ceilings, class overlap, and generalization gaps explicitly in [`eit_audit/progress.md`](eit_audit/progress.md).

## 7. Repo Safety, Git, Branching, Colab & Documentation Workflow

- **Public repo (`HyoSeop1488/EIT-Project` is PUBLIC):** Never commit secrets/tokens/credentials, personal emails, phone numbers, payment info, absolute local paths, `**/lit_cache/`, third-party PDFs/text dumps, `kit4_kit5_inspect.json`, raw `downloads/`, or derived binary `.npz` arrays — follow [`.gitignore`](.gitignore) strictly.
- **Staging safety:** Never run `git add .` or `git add -A`. Stage an explicit allowlist, then audit `git diff --cached --name-only` plus secret/path/binary checks before committing. Never force-push.
- **Branching & tests:** Keep explorations read-only inside `eit_audit/`. Promote approved changes to `src/`/`configs/` on a dedicated branch (e.g., `feat/step3b-1`) and verify parity (`python3 -m src.train_eval --smoke`, `verify_phase3a.py`, plus solver invariants for CEM/complex code: symmetry, reciprocity, zero-sum gauge, `imag_leak`, real parity, adjoint `J` vs FD).
- **Local vs Colab:** Edit `.py` modules locally, sync via GitHub (`!git pull` in Colab), keep large data/outputs on Google Drive, and copy temporary Colab notebooks to Drive before closing.
- **Licenses & language:** Check dataset licenses before use (`unknown` = never train/redistribute; `odc-by` = attribution required; `CC BY-NC` / `NC-SA` = non-commercial only; repo root currently has **no `LICENSE` file — TBD**). Keep public repo docs (`README.md`, `AGENTS.md`, `eit_audit/progress.md`) concise in technical English with relative links only; apply **EYD Edisi V** strictly to external Indonesian scientific reports (do not reference private local report paths here).

## 8. Mandatory Stop Conditions (Ask User First)

Stop and request explicit confirmation before:

1. Downloading files `> 100 MB` or from sources with unclear/restrictive licenses.
2. Modifying `src/`, `configs/`, `notebooks/`, `.gitignore`, or prior `eit_audit/stage*/` archives.
3. Promoting literature values into `configs/dielectric_params.json`.
4. Running `git commit`, `git push`, `git reset`, `git clean`, or deleting local files.
5. Proceeding when a document claim contradicts an actual CSV/JSON/log output.

## 9. Ground-Truth Anchors

- [`configs/baseline_mvp.json`](configs/baseline_mvp.json) — canonical Stage 2A/2B protocol, seeds, and `int8` bundles.
- [`configs/dielectric_params.json`](configs/dielectric_params.json) — `schema 1.1` (`8+1+1` populated, `2` `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`), merged into `main` from `feat/step3b-1` (`8b40774`) via `66cf1d0` (synced at `cd2e924`; Stage 3A `db1b743` held PDF single-range values + `12` `null` slots).
- [`eit_audit/stage3b_explore_fdeit/results/proposed_dielectric_params_verified.json`](eit_audit/stage3b_explore_fdeit/results/proposed_dielectric_params_verified.json) — cited `10/100 kHz` proposal (superseded on `main` by `schema 1.1` for the `8+1+1` promoted slots; kept for provenance).
- [`README.md`](README.md) — public collaborator overview and setup instructions (synced on `main` with `cd2e924`).
- [`eit_audit/progress.md`](eit_audit/progress.md) — live snapshot, verified history, caveats, roadmap, and changelog.

*Boundary:* `feat/step3b-1` (`8b40774`: `schema 1.1` dielectrics, promoted `src/{protocols,cem_2d,tinygn,fvm3d_cem,robust_pperp,circ_cnn_shared}.py`, `tests/` `35/35 OK`, synced [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) & [`README.md`](README.md)) is **merged into `main` via `66cf1d0`** and synced with `origin/main` (`69fff05`) at `cd2e924` (Stage 3A baseline was `db1b743`). Prior `eit_audit/stage1c_ext/stage1c_c/` and `eit_audit/stage3*/` directories remain read-only checkpoints.
