% VERIFY_EIDORS_REAL_ANATOMIES
% Headless smoke verification in MATLAB R2025a (-nojvm -nosplash -batch)
% Confirms EIDORS v3.12 solves complex 10 kHz & 100 kHz CEM forward problems on:
%   1. Real UCLH SAH262.mat 3D tetrahedral human head mesh (cranial)
%   2. Real EIDORS adult_male_16el_lungs CT thorax mesh (thorax)

run('C:\Users\LENOVO\Documents\MATLAB\eidors-v3.12-ng\eidors\startup.m');
addpath('D:\Lomba\EIT-Project\eidors_pipeline');

eps0 = 8.8541878128e-12;
w10  = 2 * pi * 10e3;
w100 = 2 * pi * 100e3;

sah_path = 'C:\Users\LENOVO\Documents\MATLAB\SAH262.mat';

fprintf('\n=== [1/2] EIDORS 3D CEM Smoke: Cranial (SAH262.mat) ===\n');
[fmdl_c, tmap_c] = build_models_3d('cranial', 'sah262_path', sah_path);
g10_c  = complex(zeros(size(tmap_c)));
g100_c = complex(zeros(size(tmap_c)));
c10  = [0.0204+1j*w10*eps0*522, 0.0695+1j*w10*eps0*12466, 0.3408+1j*w10*eps0*25909, 2.0+1j*w10*eps0*109];
c100 = [0.0208+1j*w100*eps0*228, 0.0818+1j*w100*eps0*2108, 0.3619+1j*w100*eps0*8089, 2.0+1j*w100*eps0*109];
for k = 1:4
    g10_c(tmap_c == k)  = c10(k);
    g100_c(tmap_c == k) = c100(k);
end
v10_c  = fwd_solve(mk_image(fmdl_c, g10_c));
v100_c = fwd_solve(mk_image(fmdl_c, g100_c));
fprintf('  nodes=%d elems=%d ch=%d | |V10|_mean=%.4e | |V100|_mean=%.4e | phase10_med=%.2f deg\n', ...
    size(fmdl_c.nodes,1), size(fmdl_c.elems,1), numel(v10_c.meas), ...
    mean(abs(v10_c.meas)), mean(abs(v100_c.meas)), median(rad2deg(angle(v10_c.meas))));
assert(all(isfinite(v10_c.meas)) && all(isfinite(v100_c.meas)), 'Non-finite cranial solve!');

fprintf('\n=== [2/2] EIDORS 3D CEM Smoke: Thorax (adult_male_16el_lungs) ===\n');
[fmdl_t, tmap_t] = build_models_3d('thorax');
g10_t  = complex(0.3408 + 1j*w10*eps0*25909) * ones(size(tmap_t));
g100_t = complex(0.3619 + 1j*w100*eps0*8089) * ones(size(tmap_t));
g10_t(tmap_t >= 2)  = 0.0932 + 1j*w10*eps0*17170;
g100_t(tmap_t >= 2) = 0.1074 + 1j*w100*eps0*2581;
v10_t  = fwd_solve(mk_image(fmdl_t, g10_t));
v100_t = fwd_solve(mk_image(fmdl_t, g100_t));
fprintf('  nodes=%d elems=%d ch=%d | |V10|_mean=%.4e | |V100|_mean=%.4e | phase10_med=%.2f deg\n', ...
    size(fmdl_t.nodes,1), size(fmdl_t.elems,1), numel(v10_t.meas), ...
    mean(abs(v10_t.meas)), mean(abs(v100_t.meas)), median(rad2deg(angle(v10_t.meas))));
assert(all(isfinite(v10_t.meas)) && all(isfinite(v100_t.meas)), 'Non-finite thorax solve!');

fprintf('\nEIDORS_REAL_ANATOMY_SMOKE_ALL_PASS\n');
