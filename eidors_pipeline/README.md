# EIDORS 3D Multi-Area Data Factory (`Gate 0`)

This folder provides the standardized **Gate 0** *in silico* data factory for **QUICK-EIT Multi-Area** across three representative anatomical modes:

1. **`cranial`** — Real 3D human head mesh (`SAH262.mat`: 48,394 vertices, 262,368 tets, 4 compartments: `scalp`, `skull`, `CSF`, `brain`).
2. **`thorax`** — Real EIDORS human adult thorax (`adult_male.mat` CT slice + `boundary`, `left_lung`, `right_lung`, or `mk_library_model('adult_male_16el_lungs')`).
3. **`extremity`** — 3D anatomical limb cross-section (`skin/fat`, `muscle`, `tibia/fibula` or `femur` bone, representing arm/thigh/calf soft-tissue screening).

## Standardized Gate 0 Dataset Schema (`.mat` / `.npz`)

Every generated dataset (whether from MATLAB/Octave EIDORS or the local Python 3D FVM-CEM generator) exports the **same fields** so Lapis 1 (Robustness), Lapis 2 (TinyML `CircCNN_shared_H8`), and Lapis 3 (Deep Learning) consume one unified format with zero rework:

- `V_10k` (`complex128`, `(N, M)`): Complex boundary voltages at `10 kHz`.
- `V_100k` (`complex128`, `(N, M)`): Complex boundary voltages at `100 kHz`.
- `V_ref_10k`, `V_ref_100k` (`complex128`, `(S, M)`): Per-subject healthy baseline voltages.
- `label_bin` (`int64`, `(N,)`): `0 = Normal`, `1 = Anomaly`.
- `sector8` (`int64`, `(N,)`): `0..7` angular sector (`-1` for normal).
- `lesion_xyz_r` (`float64`, `(N, 4)`): `[x_mm, y_mm, z_mm, r_mm]` (`0` for normal).
- `mask_3d` (`uint8`, `(N, H, W)`): Ground-truth 2D/axial lesion mask aligned with the anatomical slice (stored at Gate 0 for Lapis 3 Deep Learning & MRI/CT overlay).
- `anatomy_slice` (`uint8`, `(H, W)`): Tissue compartment map of the belt plane for visual overlay.
- `meta_shift` (`float64`, `(N, 3)`): `[d_theta_deg, d_z_mm, zl_scale]` belt/contact perturbation metadata.
- `subject_id` (`int64`, `(N,)`): Subject/anatomy ID for strictly disjoint `train/val/test` splits.
- `mode` (`str`), `protocol` (`str`): e.g. `cranial|thorax|extremity`, `opp_unique_d8` (`M=96`) or `skip5_d6` (`M=192`).

## Running in MATLAB / GNU Octave (EIDORS v3.12)

```matlab
% From MATLAB inside eidors_pipeline/ (adjust paths to your local EIDORS & SAH262.mat):
run('/path/to/eidors-v3.12-ng/eidors/startup.m');
generate_eidors_dataset('cranial',   'data/cranial_eidors_gate0.mat',   'sah262_path', '/path/to/SAH262.mat');
generate_eidors_dataset('thorax',    'data/thorax_eidors_gate0.mat');
generate_eidors_dataset('extremity', 'data/extremity_eidors_gate0.mat');
```

## Running Locally on Linux (Python 3D FVM-CEM using the exact `SAH262.mat` & EIDORS `adult_male.mat` geometries)

```bash
python3 eidors_pipeline/generate_local_3d_dataset.py --mode all --out-dir eidors_pipeline/data
```
