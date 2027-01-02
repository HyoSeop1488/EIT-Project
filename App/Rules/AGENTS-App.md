# AGENTS-App.md — Operational Rules for QUICK-EIT Prototype App (`App/`)

Single source of operational rules for working on the QUICK-EIT prototype inside `App/`. This file **inherits all non-negotiable rules** from root [`AGENTS.md`](../../AGENTS.md) and takes [`app_requirements_specification.md`](app_requirements_specification.md) as the product source of truth.

**Current Phase Status (Locked v6 — Tokenized in FigCraft):** **Design locked, pre-app-code (Gate A review ready).** `App/design/quick-eit-base-layout.figcraft` holds all **8 runtime state frames** (`QUICK-EIT_v6_*`), untouched `ui.shadcn.com_` reference node `[88]`, **`27` semantic Variables** (`quick-eit` collection, `dark` mode, `1,066` bindings), and **`7` reusable Components / Component Sets** (`22` variants, `56` live instances on Page 1; mains on Page 2 `Components`). No application code (`App/backend/`, `App/frontend/`) has been created yet; wait for explicit user approval before writing app code.

## 1. Mandatory Session Startup Checklist

Before designing, editing, or reporting in any session:

1. Read root [`AGENTS.md`](../../AGENTS.md).
2. Read [`eit_audit/progress.md`](../../eit_audit/progress.md) and root [`README.md`](../../README.md).
3. Read this file (`App/Rules/AGENTS-App.md`).
4. Read [`app_requirements_specification.md`](app_requirements_specification.md).
5. Check `App/openspec/` (`App/openspec/config.yaml` and `App/openspec/changes/design-research-and-figcraft/`).
6. Run `git status --short` and `git log -n 5 --oneline`.
7. Inspect backing `src/`, `eidors_pipeline/`, and `App/design/` files directly before referencing any API, metric, token, or status.

## 2. Workspace Isolation & Read-Only Boundary

- **Writable scope:** Strictly inside `App/` (`App/Rules/`, `App/openspec/`, `App/design/`, `App/backend/`, `App/frontend/`, `App/tests/`, `App/README.md`). Never initialize `openspec/` at the repository root.
- **Strictly READ-ONLY (do NOT edit, move, format, or delete):** Everything outside `App/`, including `src/`, `configs/`, `eidors_pipeline/`, `tests/`, `AUDIT.md`, `eit_audit/`, `kti_mtic2027/`, root `AGENTS.md`, root `README.md`, `*.npz`, and the pre-existing local `M .gitignore` edit.
- **Font file rule:** Keep `App/Pix32.ttf` in place locally and **uncommitted** (skip license checks/replacements; do not edit `.gitignore`).
- **No unapproved installs:** Use existing `./.venv_eit/bin/python` (`Python 3.11.15`) and Python stdlib + vanilla HTML/CSS/SVG/Canvas. Ask the user explicitly before installing any new package or CLI tool.

## 3. Source of Truth & Scope Lock (Locked v6)

- Follow [`app_requirements_specification.md`](app_requirements_specification.md) and `App/openspec/changes/design-research-and-figcraft/design.md`:
  - **In-scope:** Single-screen embedded hardware UI (`680×416` outer `B1` Soft Charcoal bezel `#262626`/`#171717`/`#404040` + `480×320` `3:2` logical `#0A0A0A` dark TFT).
  - **Single visual mode:** Low-resolution colored **8-Sector Ring (`Grid` only)** labeled **`S1`–`S8`** (`display_sector = sec8 + 1`, CCW from `0° / E1`). `Heat` mode and `SOURCE` panel are removed from the device face for doctor/patient clarity.
  - **Typography & Copy:** `Pix32.ttf` (`UPM 1200`), native `12 px` (`1×`) and `24 px` (`2×`) only, selective uppercase (**zero** lowercase `g`, `p`, or `q`).
  - **Compact readouts (4 cards + banner):** Status Banner, `TYPE` (`Resistive` / `Conductive` / `None` / `Fault` / `Error`), `LOCATION` (`S1`–`S8` only or `—`, no `%`), `SIGNAL` (**`F1` `ΔL` margin band `pw[-3.0, +6.0]`**, no ratio `×` or `%`), and `SCAN AREA` (uppercase TA2/FIPAT: `REGIO FEMORALIS`, `REGIO CRURALIS`, `REGIO ANTEBRACHII`, `REGIO THORACIS`, `REGIO CRANII`).
  - **8 locked runtime states:** `Standby`, `NoAnomaly`, `Borderline`, `AnomalyResistive`, `AnomalyConductive`, `OverflowCap`, `SensorFault`, `InvalidCal`.
  - **Acquisition flow (app phase):** Offline replay / file upload (`.npz` / `.csv` / `.json`) behind a clean `FrameSource` adapter (`FileReplaySource` + placeholder `SerialStreamSource` slot).
  - **Explicitly excluded:** `breast_planar`, `*_planar`, `thorax_hr.npz`, multi-page dashboards, user auth, cloud backend, high-res CT/MRI reconstruction, SaaS chrome, and live hardware/BLE/USB drivers.

## 4. Human Gates & FigCraft Asset Discipline

- **Design-first lock:** Do **not** alter locked v6 visual hexes, `Pix32.ttf` `12/24 px`, copy, layout, `F1` `ΔL` bar math, or untouched reference node `[88]` without user sign-off.
- **Gate A (mandatory before app code):** User approves locked v6 FigCraft document (Variables + Components + 8 frames), updated `App/Rules/`, and `App/openspec/` before writing `App/backend/` or `App/frontend/`.
- **Gate C (mandatory before git writes):** Present results and explicit allowlist of files under `App/`. Do **not** run `git add`, `git commit`, `git push`, or merge into `main` without explicit user approval.
- **Fail closed:** Stop immediately if disk facts contradict specs, if edits outside `App/` are needed, if new dependencies are requested, or if a required command/tool is blocked.

## 5. Real Pipeline & Two-Tier Scientific Honesty

- Import and reuse the real `ring_g2a` pipeline read-only from `src/` / `eidors_pipeline/`: `CircCNN_shared_H8` (`SharedEquivCircCNN`), opt-in `B1_w15` (`ci_clip_abs=1.2`, `use_rho_perp=True`, `rho_clip=5.0`, `w_2cls=1.5`), `W3a_wn_q95_max`, and `P⊥` / `rho_perp` preprocessing. Never copy-paste modified math or mock metrics as real inference outputs.
- **Two-tier disclosure split (locked v6):**
  - **In-frame outer chassis footer:** `PROTOTYPE · NON-CLINICAL` (uncluttered for doctors and patients).
  - **Mandatory external essay caption** paired with every published figure/screenshot:
    - Scope tags: `SIMULATED_INT8_EVAL · NON_CLINICAL_PHANTOM · MCU_NOT_YET_TESTED · SANDBOX_SINGLE_GEOMETRY` (add `DESKTOP_CPU_TIMING_ONLY` if timing numbers appear).
    - Footprint (verified against `eidors_pipeline/demo_outputs/gate0_ring_b1_w15_w3a_post_apply_summary.json`): `1.68 KiB (1,716 B) ESTIMATED_INT8_BYTES · 14,944 MACs · W3a +0 B / +0 MACs` (excludes SRAM activation buffers and MCU runtime overhead).
    - Raw decision values & caveat: exact `ΔL`, `score`, `th_val`, `1.93×` (`cranial_ring`) vs `91.54×` (`thigh_ring`) ratio-ceiling rationale, and explicit `MOCKUP_ILLUSTRATIVE` tag when static illustrative values are shown.

## 6. Display Color, Hardware & Print Notes

- **CVD & grayscale separation:** `#38BDF8` (`HIGHER COND.`, solid) vs `#F97316` (`LOWER COND.`, diagonal `#0A0A0A` hatch) plus distinct icons/text tags across all status states (`○ Ready`, `● SCANNING`, amber `FAULT` / hollow `NO CAL`, rounded `radius/xs` alert triangle).
- **`RGB565` hardware quantization note:** When porting dark neutral tokens (`#0A0A0A`, `#171717`, `#1E1E1E`, `#262626`, `#282828`, `#2E2E2E`, `#404040`) to a physical `RGB565` TFT panel, audit even-`g6` channel rounding so subtle surface steps (e.g., `#171717` vs `#1E1E1E` vs `#262626`) do not collapse or tint green/magenta.
- **Essay print width guideline:** Lay out multi-frame v6 grids at **`>= 170 mm` 2-column print width** so native `12 px` `Pix32` text and diagonal `#0A0A0A` hatches stay crisp in both color and grayscale print.

## 7. Public-Repo Hygiene & Git Safety

- **Zero sensitive/local strings** in any created file, SVG, log, or stdout summary: no OS absolute local paths (Unix home/Users roots or Windows drive-letter user roots), emails, tokens, API keys, secrets, or phone numbers. Use repo-relative paths only.
- **Git safety:** Never run `git add .` or `git add -A`. Never stage, stash, revert, or modify pre-existing `M .gitignore`. Never commit `App/Pix32.ttf`. Never force-push.
- **No untrusted execution:** Never execute downloaded third-party scripts; validate uploaded `.npz` with `allow_pickle=False`, strict shape/dtype/finiteness checks, and size limits.

## 8. Verification Criteria

### 8.1 Design Lock Milestones (Current State)

1. `App/design/quick-eit-base-layout.figcraft` contains all `8` `QUICK-EIT_v6_*` frames, untouched node `[88]`, **`27` Variables** (`quick-eit` / `dark`), **`7` Components (`22` variants, `56` instances)**, `0` lowercase `g/p/q`, and `0` missing `Pix32` glyphs.
2. `design.audit` (`scope: "page"`) reports `0 high`, `0 medium` (current: `score 73.0`, `55 low`).
3. Pixel parity verified against pre-token v6 PNGs (`6/8` exact `0 px`; `SensorFault`/`InvalidCal` `24 px` strictly from `radius/xs` alert-bang unification).
4. `openspec validate --all --strict` passes inside `App/`; root `openspec/` stays absent.
5. Hygiene scan across `App/` returns `0` hits; `git status --short` shows only `M .gitignore` (untouched) and `?? App/`.

### 8.2 Implementation Milestones (Post-Gate A, Before Gate C Handover)

1. All backend and integration tests pass via `./.venv_eit/bin/python`, including parity check against `eidors_pipeline/demo_outputs/gate0_ring_b1_w15_w3a_post_apply_summary.json` and valid/invalid file handling across all 5 ring anatomies (`opp8` + `skip5`).
2. Rendered UI verified visually across all 8 runtime states (`Grid` mode, `F1` `ΔL` bar, TA2 labels, `FrameSource` upload/error paths) with zero clipping/overlap.
3. Hygiene scan returns `0` hits; `git status --short` confirms only `M .gitignore` and `?? App/`.
4. `App/README.md` documents launch command, `FrameSource` interface, scope tags, and test status.
