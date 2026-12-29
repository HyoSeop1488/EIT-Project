function [fmdl, tissue_map] = build_models_3d(mode, varargin)
% BUILD_MODELS_3D  Construct 3D CEM EIDORS forward models for QUICK-EIT Multi-Area.
%
% Supported modes:
%   'cranial'   - Loads UCLH SAH262.mat (4 compartments: skull, brain, scalp, CSF)
%                 and attaches 16 staggered 2-ring (G2a) surface electrodes.
%   'thorax'    - Loads EIDORS mk_library_model('adult_male_16el_lungs').
%   'extremity' - Builds a 3D anatomical limb cylinder (skin/fat, muscle, bone)
%                 with 16 circular CEM electrodes.
%
% Requires EIDORS v3.12+ initialized via startup.m.

p = inputParser;
addRequired(p, 'mode', @ischar);
addParameter(p, 'sah262_path', 'SAH262.mat', @ischar);
addParameter(p, 'z_contact', 0.01, @isnumeric);
parse(p, mode, varargin{:});
opts = p.Results;

switch lower(mode)
    case 'cranial'
        if exist(opts.sah262_path, 'file') ~= 2
            error('SAH262.mat not found at: %s', opts.sah262_path);
        end
        S = load(opts.sah262_path, 'vtx', 'tri', 'materials');
        fmdl = eidors_obj('fwd_model', 'quick_eit_cranial_sah262');
        fmdl.nodes = double(S.vtx) * 1e-3; % mm -> m
        fmdl.elems = double(S.tri);
        fmdl.boundary = find_boundary(fmdl.elems);
        fmdl.gnd_node = 1;
        fmdl.solve = @fwd_solve_1st_order;
        fmdl.system_mat = @system_mat_1st_order;
        fmdl.jacobian = @jacobian_adjoint;

        % Attach 16 staggered G2a electrodes around scalp surface (z = 10 / 34 mm)
        b_nodes = unique(fmdl.boundary(:));
        b_xyz = fmdl.nodes(b_nodes, :);
        n_el = 16;
        z_levels = [0.010, 0.034]; % meters in SAH262 frame
        el_radius = 0.008;         % 8 mm patch radius
        for k = 1:n_el
            ang = (k - 1) * (2 * pi / n_el);
            zk = z_levels(mod(k - 1, 2) + 1);
            % Find scalp nodes near (ang, zk)
            node_ang = atan2(b_xyz(:,2), b_xyz(:,1));
            ang_diff = abs(atan2(sin(node_ang - ang), cos(node_ang - ang)));
            z_diff = abs(b_xyz(:,3) - zk);
            score = ang_diff * 0.09 + z_diff;
            [~, idx] = min(score);
            center = b_xyz(idx, :);
            d = sqrt(sum((b_xyz - center).^2, 2));
            el_nodes = b_nodes(d <= el_radius);
            if isempty(el_nodes)
                el_nodes = b_nodes(idx);
            end
            fmdl.electrode(k).nodes = el_nodes(:)';
            fmdl.electrode(k).z_contact = opts.z_contact;
        end

        % Tissue IDs from SAH262: 1=skull, 2=brain, 3=scalp, 4=CSF
        tissue_map = double(S.materials.ref(:));

    case 'thorax'
        fmdl = mk_library_model('adult_male_16el_lungs');
        n_elems = size(fmdl.elems, 1);
        tissue_map = ones(n_elems, 1); % 1 = thorax background
        if isfield(fmdl, 'mat_idx') && numel(fmdl.mat_idx) >= 3
            tissue_map(fmdl.mat_idx{2}) = 2; % right lung
            tissue_map(fmdl.mat_idx{3}) = 3; % left lung
        end

    case 'extremity'
        % 3D cylindrical anatomical limb (r=65 mm, h=160 mm) with 16 electrodes
        fmdl = mk_library_model('cylinder_16x1el_coarse');
        % Scale unit cylinder to physiological limb (diameter ~130 mm, height ~160 mm)
        fmdl.nodes(:,1:2) = fmdl.nodes(:,1:2) * 0.065;
        fmdl.nodes(:,3)   = (fmdl.nodes(:,3) - mean(fmdl.nodes(:,3))) * 0.160;
        cent = interp_mesh(fmdl);
        r = sqrt(cent(:,1).^2 + cent(:,2).^2);
        % 1=skin/fat (outer 10 mm), 2=muscle, 3=bone (eccentric tibia/femur)
        d_bone = sqrt((cent(:,1) - 0.012).^2 + (cent(:,2) + 0.008).^2);
        tissue_map = 2 * ones(size(cent, 1), 1);
        tissue_map(r >= 0.055) = 1;
        tissue_map(d_bone <= 0.016) = 3;

    otherwise
        error('Unsupported mode: %s (expected cranial | thorax | extremity)', mode);
end

% Configure opposite drive without antiparallel duplicates (opp_unique_d8: 8 drives x 12 = 96 ch)
[stim, meas_sel] = mk_stim_patterns(16, 1, '{op}', '{ad}', {'no_meas_current'}, 1e-3);
stim = stim(1:8);
meas_sel = meas_sel(1:(8 * 16)); % raw selector has 16 meas pairs per drive
fmdl.stimulation = stim;
fmdl.meas_select = meas_sel;
fmdl.normalize_measurements = 0;
end
