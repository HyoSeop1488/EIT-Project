function generate_eidors_dataset(mode, out_mat_path, varargin)
% GENERATE_EIDORS_DATASET  Generate Gate 0 complex fdEIT (10 & 100 kHz) dataset in EIDORS.
%
% Exports a standardized .mat (v7) file with:
%   V_10k, V_100k, V_ref_10k, V_ref_100k, label_bin, sector8,
%   lesion_xyz_r, mask_3d, anatomy_slice, meta_shift, subject_id, mode, protocol.
%
% Example:
%   generate_eidors_dataset('thorax', 'data/thorax_eidors_gate0.mat', 'n_samples', 80);

p = inputParser;
addRequired(p, 'mode', @ischar);
addRequired(p, 'out_mat_path', @ischar);
addParameter(p, 'n_samples', 60, @isnumeric);
addParameter(p, 'seed', 42, @isnumeric);
addParameter(p, 'sah262_path', 'SAH262.mat', @ischar);
parse(p, mode, out_mat_path, varargin{:});
opts = p.Results;

rng(opts.seed);
[fmdl, tissue_map] = build_models_3d(mode, 'sah262_path', opts.sah262_path);
cent = interp_mesh(fmdl);

% Dual-frequency admittivity gamma = sigma + j * 2*pi*f * eps0 * eps_r (Gabriel 1996c / schema 1.1)
eps0 = 8.8541878128e-12;
w10  = 2 * pi * 10e3;
w100 = 2 * pi * 100e3;

[g10_base, g100_base, g10_lesion, g100_lesion, r_range, z_band] = ...
    get_mode_dielectrics(mode, tissue_map, w10, w100, eps0);

img10 = mk_image(fmdl, g10_base);
img100 = mk_image(fmdl, g100_base);
v_ref10 = fwd_solve(img10);
v_ref100 = fwd_solve(img100);
M = numel(v_ref10.meas);

N = opts.n_samples;
H = 48; W = 48;
V_10k = complex(zeros(N, M));
V_100k = complex(zeros(N, M));
V_ref_10k = repmat(v_ref10.meas(:).', 1, 1);
V_ref_100k = repmat(v_ref100.meas(:).', 1, 1);
label_bin = zeros(N, 1, 'int64');
sector8 = -ones(N, 1, 'int64');
lesion_xyz_r = zeros(N, 4);
mask_3d = zeros(N, H, W, 'uint8');
meta_shift = zeros(N, 3);
subject_id = zeros(N, 1, 'int64');

% Axial slice grid for mask_3d & anatomy_slice
x_lim = [min(cent(:,1)), max(cent(:,1))];
y_lim = [min(cent(:,2)), max(cent(:,2))];
gx = linspace(x_lim(1), x_lim(2), W);
gy = linspace(y_lim(1), y_lim(2), H);
[GX, GY] = meshgrid(gx, gy);
anatomy_slice = zeros(H, W, 'uint8');

for i = 1:N
    is_pos = (i <= round(0.65 * N));
    d_th = 0.25 * randn();
    d_z  = 0.50 * randn();
    zl_s = 1.0 + 0.05 * randn();
    meta_shift(i, :) = [d_th, d_z, zl_s];

    g10 = g10_base;
    g100 = g100_base;

    if is_pos
        ang = 2 * pi * rand();
        rad = r_range(1) + (r_range(2) - r_range(1)) * rand();
        lx = rad * cos(ang);
        ly = rad * sin(ang);
        lz = z_band(1) + (z_band(2) - z_band(1)) * rand();
        lr = 0.012 + 0.008 * rand();

        dist = sqrt((cent(:,1)-lx).^2 + (cent(:,2)-ly).^2 + (cent(:,3)-lz).^2);
        sel = dist <= lr;
        g10(sel) = g10_lesion;
        g100(sel) = g100_lesion;

        label_bin(i) = 1;
        ang_deg = mod(rad2deg(ang), 360);
        sector8(i) = int64(floor(ang_deg / 45));
        lesion_xyz_r(i, :) = [lx*1e3, ly*1e3, lz*1e3, lr*1e3];
        mask_3d(i, :, :) = uint8(((GX - lx).^2 + (GY - ly).^2) <= lr^2);
    end

    img10.elem_data = g10;
    img100.elem_data = g100;
    s10 = fwd_solve(img10);
    s100 = fwd_solve(img100);
    V_10k(i, :) = s10.meas(:).';
    V_100k(i, :) = s100.meas(:).';
end

protocol = 'opp_unique_d8';
out_dir = fileparts(out_mat_path);
if ~isempty(out_dir) && exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end
save(out_mat_path, 'V_10k', 'V_100k', 'V_ref_10k', 'V_ref_100k', ...
     'label_bin', 'sector8', 'lesion_xyz_r', 'mask_3d', 'anatomy_slice', ...
     'meta_shift', 'subject_id', 'mode', 'protocol', '-v7');
fprintf('[EIDORS Gate 0] Saved %d samples (%s) -> %s\n', N, mode, out_mat_path);
end

function [g10, g100, g10_l, g100_l, r_range, z_band] = get_mode_dielectrics(mode, tmap, w10, w100, eps0)
n = numel(tmap);
g10 = complex(zeros(n, 1));
g100 = complex(zeros(n, 1));
switch lower(mode)
    case 'cranial'
        % 1=skull, 2=brain, 3=scalp, 4=CSF (Gabriel 1996c 10/100 kHz)
        c10  = [0.0204+1j*w10*eps0*522, 0.0695+1j*w10*eps0*12466, 0.3408+1j*w10*eps0*25909, 2.0+1j*w10*eps0*109];
        c100 = [0.0208+1j*w100*eps0*228, 0.0818+1j*w100*eps0*2108, 0.3619+1j*w100*eps0*8089, 2.0+1j*w100*eps0*109];
        for k = 1:4
            g10(tmap == k) = c10(k);
            g100(tmap == k) = c100(k);
        end
        g10_l  = 0.300 + 1j*w10*eps0*18000;
        g100_l = 0.353 + 1j*w100*eps0*3897;
        r_range = [0.015, 0.045];
        z_band  = [0.005, 0.035];
    case 'thorax'
        % 1=thorax muscle/bg, 2/3=inflated lung (Gabriel 1996c)
        g10(:)  = 0.3408 + 1j*w10*eps0*25909;
        g100(:) = 0.3619 + 1j*w100*eps0*8089;
        g10(tmap >= 2)  = 0.0932 + 1j*w10*eps0*17170;
        g100(tmap >= 2) = 0.1074 + 1j*w100*eps0*2581;
        g10_l  = 0.700 + 1j*w10*eps0*5248;  % pleural effusion / fluid
        g100_l = 0.703 + 1j*w100*eps0*5120;
        r_range = [0.030, 0.090];
        z_band  = [-0.020, 0.020];
    case 'extremity'
        % 1=fat/skin, 2=muscle, 3=cortical bone (Gabriel 1996c)
        g10(tmap == 1)  = 0.0238 + 1j*w10*eps0*1085;
        g100(tmap == 1) = 0.0244 + 1j*w100*eps0*101;
        g10(tmap == 2)  = 0.3408 + 1j*w10*eps0*25909;
        g100(tmap == 2) = 0.3619 + 1j*w100*eps0*8089;
        g10(tmap == 3)  = 0.0204 + 1j*w10*eps0*522;
        g100(tmap == 3) = 0.0208 + 1j*w100*eps0*228;
        g10_l  = 0.700 + 1j*w10*eps0*5248;  % hematoma / edema
        g100_l = 0.703 + 1j*w100*eps0*5120;
        r_range = [0.015, 0.042];
        z_band  = [-0.020, 0.020];
end
end
